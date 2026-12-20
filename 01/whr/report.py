"""Write a reproducible decision from transcripts, stage receipts and saved weights."""
import time
from pathlib import Path
from statistics import mean

from .analysis import audit_predictions, paired_changes, paired_intervals, read
from .engine import BASE, log, write_json
from .experiment import MIN_GAIN, MIN_SCORE
from .merge import fingerprint
from .tasks import OLD, TASKS

NAMES = ["取模", "字母移位", "SQL 条件", "坐标", "布尔", "进制"]
STAGES = {"base": "底座", "seq": "顺序 LoRA", "full": "全量 SFT", "iso": "隔离候选",
          "ties": "TIES v1", "t6": "再学 T6", "mean": "增量平均", "ties_alt": "TIES 0.7 / 1.2",
          "distill": "历史蒸馏", "ce": "v1 + 5% 真值重放", "t6_replay": "v1 + T6 与重放"}


def avg(scores):
    return mean(scores[t] for t in OLD)


def collect(run):
    stages = {p.stem: read(p) for p in (run / "stages").glob("*.json")}
    records = {k: v for k, v in stages.items() if k not in ("seq", "full")}
    for k in ("seq", "full"):
        records.update({f"{k}_{t}": stages[k][t] for t in OLD})
    details = audit_predictions(run, records)
    write_json(run / "diagnostics.json", details)
    scores = {k: v["test"] for k, v in stages.items() if k in STAGES and "test" in v}
    scores["iso"] = {t: stages[f"iso_{t}"]["test"][t] for t in OLD}
    transfer = {}
    for key in ("seq", "full"):
        curve = {t: stages[key][t]["test"] for t in OLD}
        scores[key] = curve[OLD[-1]]
        bwt = mean(scores[key][t]-curve[t][t] for t in OLD[:-1])
        transfer[key] = {"curve": curve, "bwt": bwt}
    models = {}
    for key, path in [("base", BASE), ("ties", run / "TIES-v1"), ("t6", run / "白马模型")]:
        spec = fingerprint(path)
        if any(spec[k] != stages[key]["model"][k] for k in spec):
            raise ValueError(f"权重与评测时不一致 {path}")
        if list(path.glob("*adapter*")) or len(list(path.glob("*.safetensors"))) != 1:
            raise ValueError(f"主干目录含额外权重 {path}")
        models[key] = spec
    return stages, scores, transfer, models


def decide(run, stages, scores, transfer, models):
    old = {k: avg(v) for k, v in scores.items()}
    retention = 100*old["ties"]/old["iso"] if old["iso"] else None
    drop = old["ties"] - old["t6"]
    gain = scores["t6"]["t6"] - scores["ties"]["t6"]
    elapsed = read(run / "primary_time.json")["seconds"]
    ready = [t for t in OLD if stages[f"iso_{t}"]["route"] != "base"]
    checks = {
        "retention": retention is not None and retention >= 95,
        "size": all(m["parameters"] == models["base"]["parameters"]
                    and m["topology"] == models["base"]["topology"] for m in models.values()),
        "drift": drop < 3,
        "time": elapsed <= 86400,
        "acquisition": len(ready) == len(OLD) and all(
            scores[k][t] >= MIN_SCORE for k in ("iso", "ties", "t6") for t in OLD),
        "learn_t6": stages["t6"]["accepted"] and scores["t6"]["t6"] >= MIN_SCORE and gain >= MIN_GAIN,
    }
    return dict(verdict="Go" if all(checks.values()) else "No-Go", checks=checks, ready=ready, scores=scores,
                means=old, retention=retention, drop_pp=drop, gain_pp=gain, seconds=elapsed,
                bootstrap_95=paired_intervals(run), transfer=transfer, models=models,
                merge_changes=paired_changes(run, None, "ties"), t6_changes=paired_changes(run, "ties", "t6"),
                selection=read(run / "selection.json"))


def table(header, rows):
    content = [header, ["---"] + ["---:"]*(len(header)-1), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in content) + "\n"


def draw(run, result, stages):
    m, s, checks = result["means"], result["scores"], result["checks"]
    ret, drop, gain = result["retention"], result["drop_pp"], result["gain_pp"]
    intervals = result["bootstrap_95"]
    ready = "、".join(t.upper() for t in result["ready"]) or "无"
    size = [str(x["parameters"]) for x in result["models"].values()]
    primary = ["base", "seq", "full", "iso", "ties", "t6"]
    ret_text = "无法计算" if ret is None else f"{ret:.2f}%"
    def matrix(keys):
        rows = [[t.upper()+" "+name] + [f"{s[k][t]:.1f}" if t in s[k] else "—" for k in keys]
                for t,name in zip(TASKS,NAMES)]
        rows.append(["旧任务均值"] + [f"{m[k]:.1f}" for k in keys])
        return table(["准确率（%）"] + [STAGES[k] for k in keys], rows)
    out = [f"# 白马模型 WHR-01 持续学习实验 · {result['verdict']}\n",
           f"本次使用 Qwen2.5-0.5B-Instruct 和 Apple M4。每项测试 200 道未见题，整条回答精确匹配。"
           f"五个独立候选中 {len(result['ready'])} 项通过验证，登记提交的任务为 {ready}。"
           f"固定合并仍使用全部五项，以便观察失败候选的干扰。\n",
           f"合并前后旧题均分为 {m['iso']:.1f}% 和 {m['ties']:.1f}%。"
           f"再学 T6 后为 {m['t6']:.1f}%，T6 本身由 {s['ties']['t6']:.1f}% 变到 {s['t6']['t6']:.1f}%。\n",
           "## 主要结果\n", matrix(primary),
           "隔离列需已知任务并加载相应模块。TIES v1 与再学 T6 两列均来自不挂适配器的独立 BF16 主干。横线表示该阶段没有该项评测。\n",
           "## 判定\n"]
    rows = [
        ("合并保留率", ret_text, "≥95%", "retention"),
        ("底座 / v1 / v2 参数", " / ".join(size), "参数与结构不变", "size"),
        ("T6 后旧题均分下降", f"{drop:+.2f} 个百分点", "<3 个百分点", "drift"),
        ("主实验墙钟时间", f"{result['seconds']/60:.1f} 分钟", "≤24 小时", "time"),
        ("旧任务学会并保持", f"{len(result['ready'])}/5 通过提交", "全部提交且各阶段每项 ≥80%", "acquisition"),
        ("T6 学会", f"{s['t6']['t6']:.1f}%（{gain:+.1f} 个百分点）", "验证通过、≥80% 且增 ≥5 点", "learn_t6")]
    out.append(table(["指标","实测","门槛","判定"], [[a,b,c,"通过" if checks[d] else "未过"] for a,b,c,d in rows]))
    out.append(f"前四项沿用原方案。后两项为新增的防误判条件。按题配对并分任务重抽 5,000 次，保留率 95% 区间为 {intervals['retention']}%，"
               f"旧题下降区间为 {intervals['drop_pp']} 个百分点。区间只反映题目抽样，不含换训练种子的波动。\n")
    out.append("## 提交、回滚与同题变化\n")
    rows = []
    for t in OLD:
        a, b = result["merge_changes"][t], result["t6_changes"][t]
        rows.append([t.upper(), stages["base"]["valid"][t], stages[f"iso_{t}"]["valid"][t],
                     "提交" if t in result["ready"] else "退回底座",
                     f"{a['lost']} / {a['gained']}", f"{b['lost']} / {b['gained']}"])
    out.append(table(["任务","底座验证 %","隔离验证 %","路由","合并丢 / 得题数","学 T6 丢 / 得题数"],rows))
    out.append("## 两组遗忘曲线\n")
    for key, info in result["transfer"].items():
        out.append(f"**{STAGES[key]}**。学完 T5 后，前四项相对各自刚学完时平均变化 {info['bwt']:+.2f} 个百分点。\n")
        cur = info["curve"]
        out.append(table(["刚学完"]+[t.upper() for t in OLD],
                         [[t.upper()]+[cur[t].get(u,"—") for u in OLD] for t in OLD]))
    out += ["## 合并和重放对照\n",matrix(["mean","ties","ties_alt","ce" if "ce" in s else "distill","t6","t6_replay"]),
            "前四列尚未训练 T6。第四列从 v1 出发，每项取 50 条训练题再训 125 步。"
            "末列从同一个 v1 出发，在 1,200 次 T6 训练样本呈现之外加入 300 次旧题呈现，旧题缓冲区仍为 250 条。额外计算单列。\n",
            "## 证据与边界\n",
            f"主实验用时 {result['seconds']/60:.1f} 分钟，含补充对照约 {result['all_seconds']/60:.1f} 分钟。"
            "耗时从本轮创建开始，环境准备另计。\n",
            "本目录含逐题回答 predictions、各阶段收据 stages、数据指纹 data/manifest.json、判分复核 diagnostics.json 和完整指标 metrics.json。"
            "参数不增加只描述一份推理主干，训练资产与回滚副本另占空间。\n",
            "题目含任务标签，数据来自确定性规则。结论限于这套任务、顺序、样本量、模型和训练设置。没有验证开放任务、自主学习或通用对话能力。\n"]
    (run / "whr_mve_report.md").write_text("\n".join(out))


def report(run):
    stages, scores, transfer, models = collect(run)
    result = decide(run, stages, scores, transfer, models)
    previous = run / "metrics.json"
    result["all_seconds"] = (read(previous)["all_seconds"] if previous.exists()
                             else time.time() - read(run/"run.json")["start"])
    write_json(run / "metrics.json", result)
    draw(run, result, stages)
    log("实验完成", verdict=result["verdict"], checks=result["checks"], report=str(run / "whr_mve_report.md"))
    print((run / "whr_mve_report.md").read_text())


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
