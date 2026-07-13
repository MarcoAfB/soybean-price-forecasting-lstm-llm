import sys


def disableTransformersTorchvision():

    def unavailable(*args, **kwargs):
        del args, kwargs
        return False

    try:
        import transformers.utils as transformers_utils
        import transformers.utils.import_utils as import_utils
        from transformers.utils import logging as transformers_logging
    except Exception:
        return

    transformers_logging.set_verbosity_error()

    availabilityFunctions = (
        "is_torchvision_available",
        "is_torchvision_v2_available",
        "is_torchaudio_available",
        "is_speech_available",
    )
    for module in (transformers_utils, import_utils):
        for functionName in availabilityFunctions:
            if hasattr(module, functionName):
                setattr(module, functionName, unavailable)

    loadedModules = (
        sys.modules.get("transformers.image_utils"),
        sys.modules.get("transformers.audio_utils"),
    )
    for module in loadedModules:
        if module is not None:
            for functionName in availabilityFunctions:
                if hasattr(module, functionName):
                    setattr(module, functionName, unavailable)
