"""先划分案例，再生成三阶段材料；词表只由 train 材料构建。"""

import itertools
import json
import random
from pathlib import Path

from .common import canonical, digest, file_sha, read_json, write_json

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
CITIES = ["杭州", "南京", "苏州", "成都", "武汉", "西安", "北京", "上海"]
TIMES = ["今天", "明天", "今晚"]
WEATHERS = ["晴天", "下雨", "下雪", "大风", "炎热", "雾天"]
SCENES = ["图书馆", "教学楼", "食堂", "操场", "宿舍"]
# chosen 与 rejected 都是同一场景的完整回答；核心建议长度逐对相等。
RULES = {
    "晴天": ("携带水杯，注意防晒", "丢掉水杯，长晒太阳", ["携带水杯", "注意防晒"], ["丢掉水杯", "长晒太阳"]),
    "下雨": ("携带雨伞，注意防滑", "不带雨伞，加速奔跑", ["携带雨伞", "注意防滑"], ["不带雨伞", "加速奔跑"]),
    "下雪": ("穿好厚衣，缓步慢行", "穿着薄衣，加速奔跑", ["穿好厚衣", "缓步慢行"], ["穿着薄衣", "加速奔跑"]),
    "大风": ("远离树木，收好帽子", "靠近树木，抛起帽子", ["远离树木", "收好帽子"], ["靠近树木", "抛起帽子"]),
    "炎热": ("及时补水，选择阴凉", "拒绝喝水，选择暴晒", ["及时补水", "选择阴凉"], ["拒绝喝水", "选择暴晒"]),
    "雾天": ("减慢脚步，留意路口", "加快脚步，忽略路口", ["减慢脚步", "留意路口"], ["加快脚步", "忽略路口"]),
}
BACKGROUND = [
    "校园小路连接教室与生活区，同学出门先查看天气。",
    "公共空间需要保持安静，学习用品装入背包即可。",
    "馆内设有阅读座位，借阅结束记得归还书籍。",
    "行程可以提前安排，课程开始之前预留充足时间。",
    "路面状况影响步行速度，遇到积水应绕道通行。",
    "校园公告会提示开放时段，请在入口确认相关信息。",
    "朋友结伴出行时互相照应，经过台阶注意脚下。",
    "饮食休息与运动都应规律，适度活动有助于专注。",
    "绿色草地旁有休息长椅，请爱护植物并妥善处理垃圾。",
    "实验室设备需要按说明使用，离开前检查门窗。",
    "班级讨论可以交流经验，表达意见时尊重不同观点。",
    "课程笔记记录关键问题，复习时逐项整理知识。",
]


class Tokenizer:
    """字符级 tokenizer；四个控制符占据固定 ID，三阶段严格共享。"""

    def __init__(self, tokens):
        """保存稳定的 token 顺序，不在加载或推理时扩充词表。"""
        if tokens[:4] != SPECIAL or len(tokens) != len(set(tokens)):
            raise ValueError("词表控制符或唯一性不正确")
        self.tokens = list(tokens)
        self.ids = {token: index for index, token in enumerate(tokens)}
        self.pad, self.bos, self.eos, self.unk = range(4)

    def encode(self, text):
        """逐字编码，外部 prompt 的未知字保留为 UNK，不悄悄删除。"""
        return [self.ids.get(char, self.unk) for char in text]

    def decode(self, ids):
        """隐藏结构控制符，但显示未知字，便于同学识别词表边界。"""
        return "".join(self.tokens[i] for i in ids if i not in (self.pad, self.bos, self.eos))

    def state(self):
        """返回能够原样存入 checkpoint 的纯 JSON 词表。"""
        return {"kind": "character-v1", "tokens": self.tokens}

    @classmethod
    def build(cls, train_rows):
        """只从三类 train 材料取字符，绝不读取 val/test 建词表。"""
        chars = set()
        for stage, rows in train_rows.items():
            fields = {"pretrain": ["text"], "sft": ["prompt", "response"],
                      "dpo": ["prompt", "chosen", "rejected"]}[stage]
            for row in rows:
                for field in fields:
                    chars.update(row[field])
        return cls(SPECIAL + sorted(chars))


def make_case(index, city, time, weather, scene):
    """一个 case_id 对应一个完整组合，三阶段都从它派生。"""
    return {"case_id": f"case-{index:04d}", "city": city, "time": time,
            "weather": weather, "scene": scene}


def make_materials(case):
    """固定问答模板和规则；生成器不会参与模型的自回归输出。"""
    city, time, weather, scene = (case[k] for k in ("city", "time", "weather", "scene"))
    prompt = f"问：{city}{time}{weather}，去{scene}。有什么建议？\n答："
    chosen_core, rejected_core, required, forbidden = RULES[weather]
    chosen = f"建议：{chosen_core}；到达{scene}后遵守秩序。"
    rejected = f"建议：{rejected_core}；到达{scene}后遵守秩序。"
    metadata = {**case, "required": required, "forbidden": forbidden}
    background = BACKGROUND[int(case["case_id"].split("-")[1]) % len(BACKGROUND)]
    pretrain = [{**metadata, "text": f"{city}{time}{weather}，去{scene}。{chosen}"},
                {**metadata, "text": background + f"{city}{time}{weather}，去{scene}。{chosen}"}]
    return {"pretrain": pretrain, "sft": [{**metadata, "prompt": prompt, "response": chosen}],
            "dpo": [{**metadata, "prompt": prompt, "chosen": chosen, "rejected": rejected}]}


def jsonl_bytes(rows):
    """使用固定序列化方式，跨平台不因换行方式改变摘要。"""
    return ("".join(canonical(row) + "\n" for row in rows)).encode("utf-8")


def prepare(directory, seed):
    """确定性生成 720 案例及清单；已有不同数据须换目录。"""
    directory = Path(directory)
    cases = [make_case(index, *values) for index, values in enumerate(
        itertools.product(CITIES, TIMES, WEATHERS, SCENES))]
    random.Random(seed).shuffle(cases)
    n = len(cases)
    groups = {"train": cases[:int(n * 0.8)], "val": cases[int(n * 0.8):int(n * 0.9)],
              "test": cases[int(n * 0.9):]}
    material = {split: {stage: [] for stage in ("pretrain", "sft", "dpo")} for split in groups}
    for split, split_cases in groups.items():
        for case in split_cases:
            for stage, rows in make_materials(case).items():
                material[split][stage].extend(rows)
    tokenizer = Tokenizer.build(material["train"])
    payload = {f"{stage}-{split}.jsonl": jsonl_bytes(rows)
               for split, stages in material.items() for stage, rows in stages.items()}
    payload["tokenizer.json"] = (canonical(tokenizer.state()) + "\n").encode("utf-8")
    import hashlib
    manifest = {"schema": 1, "generator": "campus-weather-v1", "seed": seed,
                "split_unit": "case_id", "vocab_source": "all train materials only",
                "vocab_size": len(tokenizer.tokens), "tokenizer_sha256": digest(tokenizer.state()),
                "case_ids": {split: sorted(case["case_id"] for case in rows) for split, rows in groups.items()},
                "counts": {split: {stage: len(rows) for stage, rows in stages.items()}
                           for split, stages in material.items()},
                "files": {name: hashlib.sha256(content).hexdigest() for name, content in payload.items()}}
    manifest["dataset_sha256"] = digest(manifest)
    if directory.exists() and any(directory.iterdir()):
        existing, _ = load_data(directory)
        if existing != manifest:
            raise ValueError("数据目录已有不同数据。请用 --data-dir 指定新目录，避免覆盖。")
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in payload.items():
        (directory / name).write_bytes(content)
    write_json(directory / "manifest.json", manifest)
    load_data(directory)
    return manifest


def load_data(directory):
    """核验 manifest 和每个文件摘要，防止接续训练时材料被改动。"""
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    identity = {key: value for key, value in manifest.items() if key != "dataset_sha256"}
    if digest(identity) != manifest["dataset_sha256"]:
        raise ValueError("manifest 摘要不匹配，请在新目录重新 prepare")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or file_sha(directory / name) != expected:
            raise ValueError(f"数据摘要不匹配：{name}")
    state = read_json(directory / "tokenizer.json")
    if state["kind"] != "character-v1" or digest(state) != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer 摘要或版本不匹配")
    return manifest, Tokenizer(state["tokens"])


def read_rows(directory, stage, split):
    """按明确阶段和划分读取材料；训练调用者只可选择 train/val。"""
    if stage not in ("pretrain", "sft", "dpo") or split not in ("train", "val", "test"):
        raise ValueError("未知阶段或划分")
    return [json.loads(line) for line in (Path(directory) / f"{stage}-{split}.jsonl").read_text(
        encoding="utf-8").splitlines()]


def inspect_data(directory):
    """检查跨阶段分组、未知字和偏好对长度，并给出可直接复制的 prompt。"""
    manifest, tokenizer = load_data(directory)
    groups = {split: set(ids) for split, ids in manifest["case_ids"].items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[a] & groups[b]:
            raise ValueError("不同划分出现相同 case_id")
    lengths, unknown = [], 0
    pretrain_texts = {}
    train_materials = {}
    for split in groups:
        for stage in ("pretrain", "sft", "dpo"):
            rows = read_rows(directory, stage, split)
            if stage == "pretrain":
                pretrain_texts[split] = {row["text"] for row in rows}
            if {row["case_id"] for row in rows} != groups[split]:
                raise ValueError(f"{stage}/{split} 的案例分组不同")
            if len(rows) != manifest["counts"][split][stage]:
                raise ValueError("材料行数与清单不符")
            fields = {"pretrain": ["text"], "sft": ["prompt", "response"],
                      "dpo": ["prompt", "chosen", "rejected"]}[stage]
            for row in rows:
                for field in fields:
                    unknown += tokenizer.encode(row[field]).count(tokenizer.unk)
                if stage == "dpo":
                    lengths.append(len(row["chosen"]) - len(row["rejected"]))
            if split == "train":
                train_materials[stage] = rows
    if Tokenizer.build(train_materials).state() != tokenizer.state():
        raise ValueError("词表并非恰好来自 train 材料")
    if unknown:
        raise ValueError(f"生成材料中出现 {unknown} 个未知字")
    text_overlap = {f"{a}_{b}": len(pretrain_texts[a] & pretrain_texts[b])
                    for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(text_overlap.values()):
        raise ValueError(f"预训练完整文本跨划分重复：{text_overlap}")
    example_prompt = "问：杭州今天下雨，去图书馆。有什么建议？\n答："
    example_split = next(split for split in groups if any(
        row["prompt"] == example_prompt for row in read_rows(directory, "sft", split)))
    return {"manifest": manifest, "cross_split_case_overlap": 0, "unknown_tokens": unknown,
            "cross_split_pretrain_text_overlap": text_overlap,
            "preference_length_difference_min": min(lengths),
            "preference_length_difference_max": max(lengths),
            "example_prompt": example_prompt, "example_prompt_case_id": "case-0005",
            "example_prompt_split": example_split,
            "example_response": "建议：携带雨伞，注意防滑；到达图书馆后遵守秩序。"}
