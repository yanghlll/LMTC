import json
from pathlib import Path

import pandas as pd

from . import parsers

QWEN = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
        "auditory and visual inputs, as well as generating text and speech.")
DIRECT = "Answer with the option's letter from the given choices directly."
DAILY = """
Your task is to accurately answer multiple-choice questions based on the given video and audio together.
Select the single most accurate answer from the given choices.
Question: {}
Choices: {}
Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.
"""
WORLDSENSE_PREFIX = ("Carefully watch this video and pay attention to every detail. Based on your observations, "
                     "select the best option that accurately addresses the question.")
WORLDSENSE = """
These are the frames of a video and the corresponding audio. Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option.
Question: {}
{}
Answer: """
OMNIVIDEO = ("You are given a video. Based on the content of the video, answer the following question:\n\n"
             "Question:\n{}\n\nOptions:\n{}\n\nAnswer with the option's letter directly(e.g., A, B, C, or D)."
             "If your access to the video content is limited, at least one option that is more likely than the others must be chosen."
             "Mustn't give any other reason for can not choose!")
VIDEOMME = ("Select the best answer to the following multiple-choice question based on the video and the subtitles. "
            "Respond with only the letter (A, B, C, or D) of the correct option.\n{}\n{}\n\n" + DIRECT)
OMNIBENCH = ("Please answer the following question based on the given image and audio:\n{}.\n"
             "Please choose only one answer from the following options:\n{}.")


def lines(options):
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def strip_label(text, letter):
    text = str(text).strip()
    return text[2:].strip() if text[:1].upper() == letter and text[1:2] in (".", ")") else text


def question(qid, prompt, options, answer):
    return dict(id=str(qid), prompt=prompt, options=options, answer=answer)


def group(rows):
    items = {}
    for key, media, q in rows:
        items.setdefault(key, dict(id=key, **media, questions=[]))["questions"].append(q)
    return [items[k] for k in sorted(items)]


def daily_omni(root):
    root, count = root / "Daily-Omni", {}
    for r in json.loads((root / "qa.json").read_text()):
        v = r["video_id"]
        count[v] = count.get(v, -1) + 1
        folder = root / "Videos" / v
        options = {c[0]: c for c in r["Choice"]}
        yield (v, dict(video=folder / f"{v}_video.mp4", audio=folder / f"{v}_audio.wav"),
               question(f"{v}_{count[v]}", DAILY.format(r["Question"], r["Choice"]), options, r["Answer"].strip()[:1]))


def worldsense(root):
    root = root / "WorldSense"
    for v, r in json.loads((root / "worldsense_qa.json").read_text()).items():
        for name in sorted(k for k in r if k.startswith("task") and isinstance(r[k], dict)):
            t = r[name]
            options = {k: strip_label(o, k) for k, o in zip("ABCD", t["candidates"])}
            yield (v, dict(video=root / "videos" / f"{v}.mp4"),
                   question(f"{v}_{name}", WORLDSENSE.format(t["question"], lines(options)), options, t["answer"].strip()[:1]))


def omnivideobench(root):
    root = root / "OmniVideoBench"
    for i, r in pd.read_parquet(root / "data.parquet").iterrows():
        options = {k: strip_label(o, k) for k, o in zip("ABCDEFGH", r["options"])}
        yield (Path(r["video"]).stem, dict(video=root / r["video"]),
               question(i, OMNIVIDEO.format(r["question"], lines(options)), options, str(r["correct_option"]).strip()[:1]))


def avut(root):
    root = root / "AVUT"
    for r in json.loads((root / "AV_Human_data.json").read_text()):
        options = {k: r[f"option_{k}"] for k in "ABCD"}
        path = Path(r["video_path"])
        yield (path.stem, dict(video=root / "videos" / path.name),
               question(r["QA_id"], f"{r['question']}\nOptions:\n{lines(options)}\n{DIRECT}", options, r["answer"].strip().upper()))


def videomme(root):
    root = root / "Video-MME"
    for r in pd.read_parquet(root / "videomme/test-00000-of-00001.parquet").to_dict("records"):
        options = {k: o[2:].lstrip() for k, o in zip("ABCD", r["options"])}
        yield (r["videoID"], dict(video=root / "data" / f"{r['videoID']}.mp4"),
               question(r["question_id"], VIDEOMME.format(r["question"], lines(options)), options, r["answer"]))


def omnibench(root):
    files = sorted((root / "OmniBench/data").glob("train-*.parquet"))
    for r in pd.concat([pd.read_parquet(f) for f in files]).to_dict("records"):
        options = dict(zip("ABCD", r["options"]))
        answer = next(k for k, v in options.items() if v == r["answer"])
        media = {k: (r[k]["bytes"], Path(r[f"{k}_path"]).suffix) for k in ("image", "audio")}
        yield str(r["index"]), media, question(r["index"], OMNIBENCH.format(r["question"], lines(options)), options, answer)


def mmau_pro(root):
    root = root / "MMAU-Pro"
    for r in pd.read_parquet(root / "test.parquet").to_dict("records"):
        prompt = str(r["question"])
        if r["category"] not in ("open", "instruction following"):
            choices = "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(r["choices"]))
            prompt += "\nChoose the correct option from the following options:\n" + choices
        yield str(r["id"]), dict(audios=[root / p for p in r["audio_path"]]), question(r["id"], prompt, {}, None)


def protocol(load, parse, questions, max_new_tokens, system=QWEN, **options):
    return dict(load=load, parse=parse, count=questions, max_new_tokens=max_new_tokens, system=system,
                **{**dict(user_prefix=None, max_patches=768, total_patches=115200, decoder_threads=1, repeat_audio=False,
                          full_audio=False, truncate_audio=True, closed_prefix=False, native_media=True), **options})


BENCHMARKS = {
    "daily_omni": protocol(daily_omni, parsers.daily_omni, 1197, 10),
    "worldsense": protocol(worldsense, parsers.worldsense, 3172, 128, None, user_prefix=WORLDSENSE_PREFIX,
                           total_patches=24576, repeat_audio=True),
    "omnivideobench": protocol(omnivideobench, parsers.omnivideobench, 1000, 1024),
    "avut": protocol(avut, parsers.avut, 1734, 1024, max_patches=128, decoder_threads=0, full_audio=True, closed_prefix=True,
                     native_media=False,
                     system=QWEN + " Please analyze the video carefully and select the most appropriate answer from the given options."),
    "videomme": protocol(videomme, parsers.videomme, 2700, 1024, max_patches=128, decoder_threads=0, full_audio=True,
                         closed_prefix=True, native_media=False),
    "omnibench": protocol(omnibench, parsers.omnibench, 1142, 1024, None, truncate_audio=False, closed_prefix=True,
                          native_media=False),
    "mmau_pro": protocol(mmau_pro, parsers.free_text, 5305, 512),
}


def load(name, root):
    items = group(BENCHMARKS[name]["load"](Path(root)))
    found = sum(len(i["questions"]) for i in items)
    if found != BENCHMARKS[name]["count"]:
        raise ValueError(f"{name}: {found} questions found, {BENCHMARKS[name]['count']} expected")
    return items
