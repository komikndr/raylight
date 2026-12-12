from comfy_kitchen.tensor import base


_MISSING = object()
_tensor_methods = []
_gather_users = set()


def _patch_method(methods, cls, name, fn):
    # An FP8 subclass can inherit a method we just patched on its parent.
    methods.append((cls, name, vars(cls).get(name, _MISSING), fn))
    setattr(cls, name, fn)


def _restore_methods(methods):
    for cls, name, original, fn in reversed(methods):
        if vars(cls).get(name) is not fn:
            continue
        if original is _MISSING:
            delattr(cls, name)
        else:
            setattr(cls, name, original)
    methods.clear()


def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
    return self.layout_cls.pre_all_gather(self, mesh, outer_size)


def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
    return self.layout_cls.post_all_gather(self, all_gather_outputs, metadata, param_dtype, out=out)


class LayoutPatches:
    def __init__(self):
        self.methods = []
        self.ops = []

    @property
    def active(self):
        return self in _gather_users

    def for_layouts(self, *layouts):
        def maybe_register(op):
            def register(fn):
                if op is None:
                    return fn
                for layout in layouts:
                    original = base._LAYOUT_DISPATCH_TABLE.get(op, {}).get(layout, _MISSING)
                    self.ops.append((op, layout, original, fn))
                    base.register_layout_op(op, layout)(fn)
                return fn

            return register

        return maybe_register

    def install_gather(self, layouts, pre, post):
        for layout in layouts:
            _patch_method(self.methods, layout, "pre_all_gather", pre)
            _patch_method(self.methods, layout, "post_all_gather", post)
        if not _gather_users:
            _patch_method(_tensor_methods, base.QuantizedTensor, "fsdp_pre_all_gather", fsdp_pre_all_gather)
            _patch_method(_tensor_methods, base.QuantizedTensor, "fsdp_post_all_gather", fsdp_post_all_gather)
        _gather_users.add(self)

    def restore(self):
        # Kitchen has no unregister API. Only undo entries still owned by this patch.
        for op, layout, original, fn in reversed(self.ops):
            handlers = base._LAYOUT_DISPATCH_TABLE.get(op)
            if handlers is None or handlers.get(layout) is not fn:
                continue
            if original is _MISSING:
                del handlers[layout]
                if not handlers:
                    del base._LAYOUT_DISPATCH_TABLE[op]
            else:
                handlers[layout] = original
        self.ops.clear()
        _restore_methods(self.methods)
        _gather_users.discard(self)
        if not _gather_users:
            _restore_methods(_tensor_methods)
