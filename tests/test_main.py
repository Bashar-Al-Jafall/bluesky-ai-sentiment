import json
import os
import time
from datetime import date

import main
from bluesky_sentiment import config


def _args(**overrides):
    args = main.build_parser().parse_args(["all"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_all_reuses_posts_collected_today(tmp_path, monkeypatch):
    raw, info = tmp_path / "posts_raw.csv", tmp_path / "collect_info.json"
    monkeypatch.setattr(config, "RAW_POSTS_FILE", raw)
    monkeypatch.setattr(config, "COLLECT_INFO_FILE", info)
    args = _args()

    assert not main.collected_today(args)  # no data yet

    raw.write_text("uri\n")
    info.write_text(json.dumps({"settings": main.collect_settings(args),
                                "collected_on": date.today().isoformat()}))
    assert main.collected_today(args)
    assert not main.collected_today(_args(hashtag="LLM"))  # other settings

    info.unlink()  # older version without info: the file date decides
    assert main.collected_today(args)
    yesterday = time.time() - 2 * 86400
    os.utime(raw, (yesterday, yesterday))
    assert not main.collected_today(args)


def test_no_step_means_all():
    args = main.build_parser().parse_args(["all"])
    assert args.func is main.run_all and args.fresh is False
