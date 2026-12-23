from functools import partial

import comfy.sd
from comfy_api.latest import io
from raylight.distributed_modules.inner_attention.sol import patch_sol_attention
import comfy.model_sampling
import comfy.latent_formats
import nodes
import torch
import node_helpers
from .ray_patch_decorator import ray_patch


class LCM(comfy.model_sampling.EPS):
    def calculate_denoised(self, sigma, model_output, model_input):
        timestep = self.timestep(sigma).view(
            sigma.shape[:1] + (1,) * (model_output.ndim - 1)
        )
        sigma = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        x0 = model_input - model_output * sigma

        sigma_data = 0.5
        scaled_timestep = timestep * 10.0

        c_skip = sigma_data**2 / (scaled_timestep**2 + sigma_data**2)
        c_out = scaled_timestep / (scaled_timestep**2 + sigma_data**2) ** 0.5

        return c_out * x0 + c_skip * model_input


class ModelSamplingDiscreteDistilled(comfy.model_sampling.ModelSamplingDiscrete):
    original_timesteps = 50

    def __init__(self, model_config=None, zsnr=None):
        super().__init__(model_config, zsnr=zsnr)

        self.skip_steps = self.num_timesteps // self.original_timesteps

        sigmas_valid = torch.zeros((self.original_timesteps), dtype=torch.float32)
        for x in range(self.original_timesteps):
            sigmas_valid[self.original_timesteps - 1 - x] = self.sigmas[
                self.num_timesteps - 1 - x * self.skip_steps
            ]

        self.set_sigmas(sigmas_valid)

    def timestep(self, sigma):
        log_sigma = sigma.log()
        dists = log_sigma.to(self.log_sigmas.device) - self.log_sigmas[:, None]
        return (
            dists.abs().argmin(dim=0).view(sigma.shape) * self.skip_steps + (self.skip_steps - 1)
        ).to(sigma.device)

    def sigma(self, timestep):
        t = torch.clamp(
            (
                (timestep.float().to(self.log_sigmas.device) - (self.skip_steps - 1)) / self.skip_steps
            ).float(),
            min=0,
            max=(len(self.sigmas) - 1),
        )
        low_idx = t.floor().long()
        high_idx = t.ceil().long()
        w = t.frac()
        log_sigma = (1 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]
        return log_sigma.exp().to(timestep.device)


class RayModelSamplingDiscrete:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "sampling": (["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"],),
                "zsnr": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, sampling, zsnr):
        m = model.clone()

        sampling_base = comfy.model_sampling.ModelSamplingDiscrete
        if sampling == "eps":
            sampling_type = comfy.model_sampling.EPS
        elif sampling == "v_prediction":
            sampling_type = comfy.model_sampling.V_PREDICTION
        elif sampling == "lcm":
            sampling_type = LCM
            sampling_base = ModelSamplingDiscreteDistilled
        elif sampling == "x0":
            sampling_type = comfy.model_sampling.X0
        elif sampling == "img_to_img":
            sampling_type = comfy.model_sampling.IMG_TO_IMG
        elif sampling == "img_to_img_flow":
            sampling_type = comfy.model_sampling.IMG_TO_IMG_FLOW

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config, zsnr=zsnr)

        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelSamplingStableCascade:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "shift": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, shift):
        m = model.clone()

        sampling_base = comfy.model_sampling.StableCascadeSampling
        sampling_type = comfy.model_sampling.EPS

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelSamplingSD3:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "shift": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, shift, multiplier=1000):
        m = model.clone()

        sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
        sampling_type = comfy.model_sampling.CONST

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        original = m.get_model_object("model_sampling")
        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=shift, multiplier=multiplier)
        if hasattr(original, "noise_scale"):
            model_sampling.set_noise_scale(original.noise_scale)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelSamplingAuraFlow:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "shift": (
                    "FLOAT",
                    {"default": 1.73, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch_aura"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch_aura(self, model, shift, multiplier=1.0):
        m = model.clone()

        sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
        sampling_type = comfy.model_sampling.CONST

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=shift, multiplier=multiplier)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelNoiseScale:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "noise_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 64.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, noise_scale):
        m = model.clone()
        original = m.get_model_object("model_sampling")
        model_sampling = type(original)(m.model.model_config)
        model_sampling.set_parameters(shift=original.shift, multiplier=original.multiplier)
        model_sampling.set_noise_scale(noise_scale)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelSamplingFlux:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "max_shift": (
                    "FLOAT",
                    {"default": 1.15, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
                "base_shift": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.0, "max": 100.0, "step": 0.01},
                ),
                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": nodes.MAX_RESOLUTION,
                        "step": 8,
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": nodes.MAX_RESOLUTION,
                        "step": 8,
                    },
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, max_shift, base_shift, width, height):
        m = model.clone()

        x1 = 256
        x2 = 4096
        mm = (max_shift - base_shift) / (x2 - x1)
        b = base_shift - mm * x1
        shift = (width * height / (8 * 8 * 2 * 2)) * mm + b

        sampling_base = comfy.model_sampling.ModelSamplingFlux
        sampling_type = comfy.model_sampling.CONST

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=shift)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayModelSamplingContinuousEDM:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "sampling": (
                    [
                        "v_prediction",
                        "edm",
                        "edm_playground_v2.5",
                        "eps",
                        "cosmos_rflow",
                    ],
                ),
                "sigma_max": (
                    "FLOAT",
                    {
                        "default": 120.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.001,
                        "round": False,
                    },
                ),
                "sigma_min": (
                    "FLOAT",
                    {
                        "default": 0.002,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.001,
                        "round": False,
                    },
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, sampling, sigma_max, sigma_min):
        m = model.clone()

        sampling_base = comfy.model_sampling.ModelSamplingContinuousEDM
        latent_format = None
        sigma_data = 1.0
        if sampling == "eps":
            sampling_type = comfy.model_sampling.EPS
        elif sampling == "edm":
            sampling_type = comfy.model_sampling.EDM
            sigma_data = 0.5
        elif sampling == "v_prediction":
            sampling_type = comfy.model_sampling.V_PREDICTION
        elif sampling == "edm_playground_v2.5":
            sampling_type = comfy.model_sampling.EDM
            sigma_data = 0.5
            latent_format = comfy.latent_formats.SDXL_Playground_2_5()
        elif sampling == "cosmos_rflow":
            sampling_type = comfy.model_sampling.COSMOS_RFLOW
            sampling_base = comfy.model_sampling.ModelSamplingCosmosRFlow

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(sigma_min, sigma_max, sigma_data)
        m.add_object_patch("model_sampling", model_sampling)
        if latent_format is not None:
            m.add_object_patch("latent_format", latent_format)
        return m


class RayModelSamplingContinuousV:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "sampling": (["v_prediction"],),
                "sigma_max": (
                    "FLOAT",
                    {
                        "default": 500.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.001,
                        "round": False,
                    },
                ),
                "sigma_min": (
                    "FLOAT",
                    {
                        "default": 0.03,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.001,
                        "round": False,
                    },
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, sampling, sigma_max, sigma_min):
        m = model.clone()

        sigma_data = 1.0
        if sampling == "v_prediction":
            sampling_type = comfy.model_sampling.V_PREDICTION

        class ModelSamplingAdvanced(
            comfy.model_sampling.ModelSamplingContinuousV, sampling_type
        ):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(sigma_min, sigma_max, sigma_data)
        m.add_object_patch("model_sampling", model_sampling)
        return m


class RayRescaleCFG:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "multiplier": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, multiplier):
        model_sampling = model.get_model_object("model_sampling")
        is_flow = isinstance(model_sampling, comfy.model_sampling.CONST)

        def rescale_cfg(args):
            x_orig = args["input"]
            cond_scale = args["cond_scale"]

            if is_flow:
                x_0_cond = args["cond_denoised"]
                x_0_uncond = args["uncond_denoised"]
                x_0_cfg = x_0_uncond + cond_scale * (x_0_cond - x_0_uncond)
                dims = tuple(range(1, x_0_cond.ndim))
                ro_pos = x_0_cond.std(dim=dims, keepdim=True)
                ro_cfg = x_0_cfg.std(dim=dims, keepdim=True).clamp(min=1e-8)
                x_0_rescaled = x_0_cfg * (ro_pos / ro_cfg)
                x_0_final = multiplier * x_0_rescaled + (1.0 - multiplier) * x_0_cfg
                return x_orig - x_0_final

            cond = args["cond"]
            uncond = args["uncond"]
            sigma = args["sigma"]
            sigma = sigma.view(sigma.shape[:1] + (1,) * (cond.ndim - 1))

            # rescale cfg has to be done on v-pred model output
            x = x_orig / (sigma * sigma + 1.0)
            cond = ((x - (x_orig - cond)) * (sigma**2 + 1.0) ** 0.5) / (sigma)
            uncond = ((x - (x_orig - uncond)) * (sigma**2 + 1.0) ** 0.5) / (sigma)

            # rescalecfg
            x_cfg = uncond + cond_scale * (cond - uncond)
            ro_pos = torch.std(cond, dim=(1, 2, 3), keepdim=True)
            ro_cfg = torch.std(x_cfg, dim=(1, 2, 3), keepdim=True)

            x_rescaled = x_cfg * (ro_pos / ro_cfg)
            x_final = multiplier * x_rescaled + (1.0 - multiplier) * x_cfg

            return x_orig - (x - x_final * sigma / (sigma * sigma + 1.0) ** 0.5)

        m = model.clone()
        m.set_model_sampler_cfg_function(rescale_cfg)
        return m


class RayModelComputeDtype:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "dtype": (["default", "fp32", "fp16", "bf16"],),
            }
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "patch"
    CATEGORY = "Raylight/extra"

    @ray_patch
    def patch(self, model, dtype):
        m = model.clone()
        m.set_model_compute_dtype(node_helpers.string_to_torch_dtype(dtype))
        return m


def _patch_seamless(model, tile_x, tile_y):
    from comfy_extras.nodes_seamless import SeamlessTiling
    return SeamlessTiling.execute(model, tile_x, tile_y)[0]


class RaySeamlessTiling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        actors = io.Custom("RAY_ACTORS")
        return io.Schema(
            node_id="RaySeamlessTiling", display_name="Seamless Tiling (Ray)",
            category="Raylight/extra",
            description="Wrap image attention across the selected edges. Pair with Seamless Tiling VAE (Ray).",
            inputs=[actors.Input("ray_actors"), io.Boolean.Input("tile_x", default=True), io.Boolean.Input("tile_y", default=True)],
            outputs=[actors.Output()],
        )

    @classmethod
    def execute(cls, ray_actors, tile_x, tile_y):
        patch = partial(_patch_seamless, tile_x=tile_x, tile_y=tile_y)
        return io.NodeOutput({**ray_actors, "sampling_patches": (*ray_actors.get("sampling_patches", ()), patch)})


class RaySeamlessTilingVAE(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        vae = io.Custom("RAY_VAE")
        return io.Schema(
            node_id="RaySeamlessTilingVAE", display_name="Seamless Tiling VAE (Ray)",
            category="Raylight/extra",
            description="Wrap the full VAE input before distributed decoding, then crop the combined result.",
            inputs=[vae.Input("ray_vae"), io.Boolean.Input("tile_x", default=True), io.Boolean.Input("tile_y", default=True)],
            outputs=[vae.Output()],
        )

    @classmethod
    def execute(cls, ray_vae, tile_x, tile_y):
        options = {"path": ray_vae} if isinstance(ray_vae, str) else ray_vae.copy()
        options["seamless_tiling"] = (tile_y, tile_x)
        return io.NodeOutput(options)


class RayBlockSparseAttention(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        actors = io.Custom("RAY_ACTORS")
        return io.Schema(
            node_id="RayBlockSparseAttention", display_name="Model Sparse Attention (Ray)",
            category="Raylight/extra", is_experimental=True,
            search_aliases=["Block Sparse Attention (Sol-Attn) (Ray)", "Spark-Attn"],
            description="Use Comfy Kitchen Sol-Attn or Spark-Attn for long sequences. USP supports MiniMax H3 and WAN self-attention with ring_degree=1.",
            inputs=[
                actors.Input("ray_actors"),
                io.Float.Input("tau", default=1.3, min=0.0, max=4.0, step=0.05,
                               tooltip="Sol-Attn only. Higher thresholds keep fewer blocks exact."),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.String.Input("dense_blocks", default="", advanced=True),
                io.Int.Input("min_tokens", default=12288, min=0, max=1 << 20, step=512, advanced=True),
                io.Int.Input("extra_tokens", default=256, min=0, max=256, step=64, advanced=True,
                             tooltip="Sol-Attn only. Extra tokens to attend exactly outside the selected blocks."),
                io.Combo.Input("sink_conditioning", options=["exact_kv_and_rows", "exact_kv", "off"], advanced=True),
                io.Boolean.Input("verbose", default=False, advanced=True),
                io.Combo.Input("method", options=["sol-attn", "spark-attn"], default="sol-attn", optional=True),
                io.Float.Input("keep_percent", default=20.0, min=0.5, max=95.0, step=0.5, optional=True,
                               tooltip="Spark-Attn only. Percentage of key blocks kept exact after grouping similar keys."),
            ], outputs=[actors.Output()],
        )

    @classmethod
    def execute(cls, ray_actors, **options):
        if ray_actors["config"].worker.parallel.ring_degree > 1:
            raise ValueError("Sparse attention requires ring_degree=1.")
        patch = partial(patch_sol_attention, **options)
        return io.NodeOutput({**ray_actors, "sampling_patches": (*ray_actors.get("sampling_patches", ()), patch)})


NODE_CLASS_MAPPINGS = {
    "RaySeamlessTiling": RaySeamlessTiling,
    "RaySeamlessTilingVAE": RaySeamlessTilingVAE,
    "RayBlockSparseAttention": RayBlockSparseAttention,
    "RayModelSamplingDiscrete": RayModelSamplingDiscrete,
    "RayModelSamplingContinuousEDM": RayModelSamplingContinuousEDM,
    "RayModelSamplingContinuousV": RayModelSamplingContinuousV,
    "RayModelSamplingStableCascade": RayModelSamplingStableCascade,
    "RayModelSamplingSD3": RayModelSamplingSD3,
    "RayModelSamplingAuraFlow": RayModelSamplingAuraFlow,
    "RayModelNoiseScale": RayModelNoiseScale,
    "RayModelSamplingFlux": RayModelSamplingFlux,
    "RayRescaleCFG": RayRescaleCFG,
    "RayModelComputeDtype": RayModelComputeDtype,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RayModelSamplingDiscrete": "ModelSamplingDiscrete (Ray)",
    "RayModelSamplingContinuousEDM": "ModelSamplingContinuousEDM (Ray)",
    "RayModelSamplingContinuousV": "ModelSamplingContinuousV (Ray)",
    "RayModelSamplingStableCascade": "ModelSamplingStableCascade (Ray)",
    "RayModelSamplingSD3": "ModelSamplingSD3 (Ray)",
    "RayModelSamplingAuraFlow": "ModelSamplingAuraFlow (Ray)",
    "RayModelNoiseScale": "ModelNoiseScale (Ray)",
    "RayModelSamplingFlux": "ModelSamplingFlux (Ray)",
    "RayRescaleCFG": "RescaleCFG (Ray)",
    "RayModelComputeDtype": "ModelComputeDtype (Ray)",
}
