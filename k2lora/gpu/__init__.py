"""Code that runs next to the GPU: inside the Modal container, or in your local ai-toolkit environment.

Every module here imports only the standard library at module level. Heavy packages (torch,
transformers, yaml) are imported inside functions, where the ai-toolkit environment provides them.
k2lora copies this package into a small runtime folder and puts that folder on PYTHONPATH, so
the ai-toolkit environment never imports k2lora's own client-side dependencies.
"""
