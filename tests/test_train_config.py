import yaml

from k2lora.train.aitk_config import auto_steps, build_aitk_config, dump_yaml
from k2lora.train.modal_backend import is_checkpoint


def test_auto_steps():
    assert auto_steps(5) == 1250
    assert auto_steps(20) == 2000
    assert auto_steps(23) == 2250
    assert auto_steps(80) == 3000


def test_aitk_config_matches_krea2_preset(cfg):
    conf = build_aitk_config(cfg, name="mira_krea2_lora", n_images=20, trigger="mira_k2",
                             sample_prompts=["mira_k2, a woman, on a beach"],
                             dataset_path="/data/runs/mira/x/dataset", training_folder="/data/runs/mira/x/output")
    round_trip = yaml.safe_load(dump_yaml(conf))
    assert round_trip == conf
    proc = conf["config"]["process"][0]
    assert proc["type"] == "sd_trainer"
    assert proc["model"] == {"name_or_path": "krea/Krea-2-Raw", "arch": "krea2", "quantize": False,
                             "quantize_te": False, "low_vram": False}
    assert proc["train"]["steps"] == 2000 and proc["train"]["noise_scheduler"] == "flowmatch"
    assert proc["train"]["timestep_type"] == "linear"
    assert proc["network"] == {"type": "lora", "linear": 32, "linear_alpha": 32}
    assert proc["datasets"][0]["folder_path"] == "/data/runs/mira/x/dataset"
    assert proc["save"]["max_step_saves_to_keep"] == 9
    assert proc["trigger_word"] == "mira_k2"

    cfg.train.cache_text_embeddings = True
    cfg.train.quantize = True
    proc = build_aitk_config(cfg, name="n", n_images=20, trigger="t", sample_prompts=[], dataset_path="d",
                             training_folder="o")["config"]["process"][0]
    assert "trigger_word" not in proc and proc["model"]["quantize"] and proc["model"]["low_vram"]


def test_checkpoint_names():
    assert is_checkpoint("output/x/mira_krea2_lora_000000250.safetensors")
    assert not is_checkpoint("output/x/mira_krea2_lora.safetensors")


def test_shipped_configs_load(tmp_path):
    from pathlib import Path

    from k2lora.config import default_config_yaml, load_config

    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs" / "example.yaml").train.base_model == "krea/Krea-2-Raw"
    p = tmp_path / "k2lora.yaml"
    p.write_text(default_config_yaml("mira", "./imgs", "mira_k2", "Mira"))
    c = load_config(p)
    assert c.character.trigger == "mira_k2" and c.input_path == (tmp_path / "imgs").resolve()
