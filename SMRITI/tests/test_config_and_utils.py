from smriti.utils import Taxonomy, load_yaml


def test_taxonomy_mapping():
    tax = Taxonomy("configs/labels.yaml")
    assert tax.num_classes == 8
    assert tax.map_ucf_folder("NormalVideos").name == "normal"
    assert tax.map_ucf_folder("Fighting").name == "fight"
    assert tax.map_ucf_folder("RoadAccidents").name == "accident"
    assert tax.map_ucf_folder("Arson").name == "fire_explosion"
    assert tax.map_ucf_folder("Shooting").name == "weapon_shooting"
    assert tax.map_ucf_folder("Robbery").name == "robbery_theft"
    assert tax.map_ucf_folder("Vandalism").name == "vandalism_arrest"
    assert tax.format_hms(760.0) == "00:12:40"


def test_configs_loadable():
    for cfg in [
        "configs/labels.yaml",
        "configs/train_video.yaml",
        "configs/infer.yaml",
        "configs/compress.yaml",
        "configs/tiering.yaml",
    ]:
        data = load_yaml(cfg)
        assert isinstance(data, dict) and len(data) > 0
