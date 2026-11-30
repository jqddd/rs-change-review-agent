"""Evidence-bound transitions for a requested single-tile building review."""
import json
from pathlib import Path
import re
from uuid import uuid4


SCOPE = """仅当用户要求两期建筑影像的检测、复核和统计报告，并适用于单块建筑检测时启用。
本流程支持变化像素占比和区域统计。独立统计、需要其他指标、别的场景、多算法或拼接需求返回 null。"""
INTENT = """提取本轮的处理授权。本机已收到双期输入路径，影像是否可用由后续工具检查。
返回 JSON，字段和类型示例为 {"repair":"inspect","mask_policy":"retain","alignment_quote":"","policy_quote":"","size":16}。
alignment_quote 为数据提供方明确确认本次影像已经对齐的原文，否则为空字符串；
条件句、检查要求、模型推断都不属于对齐依据。repair 为 match 或 inspect：允许针对曝光异常修复时选 match。
mask_policy 为 retain（默认保留）、adopt（明确授权排除小斑块）、supplement（要求翻转补证后人工确认）。
对于 adopt 或 supplement，policy_quote 必须逐字引用该授权或要求，size 是用户给出的小斑块像素阈值；
retain 使用空 policy_quote 和 size=16。不要把条件式转人工解释为一律禁止报告。"""


BACKENDS = {"tinycd": "detect_building_change", "bit": "bit_detect_building_change",
            "snunet": "snunet_detect_building_change"}


def task_contract(llm, question, context, tools, required=False, backend=None):
    named = re.findall(r"(?<![a-z0-9])(tinycd|bit|snunet)(?![a-z0-9])", question, re.I)
    if named and "建筑" in question:
        directives = re.findall(r"(不要|禁止|不得|不能|勿|不)?\s*(?:指定|使用|选用|选择|改用|用)\s*(tinycd|bit|snunet)(?![a-z0-9])", question, re.I)
        excluded = {name.lower() for neg, name in directives if neg}
        choices = {name.lower() for neg, name in directives if not neg}
        mentioned = {name.lower() for name in named}
        if not directives and mentioned == {"tinycd"}:
            choices = mentioned
        if len(choices) != 1 or choices & excluded or mentioned != choices | excluded:
            raise ValueError("请明确指定单个建筑检测后端。")
        selected = choices.pop()
        if backend and backend != selected:
            raise ValueError("请求与命令行指定的检测后端不一致。")
        backend = selected
    required = required or backend is not None
    backend = backend or "tinycd"
    requested_review = all(word in question for word in ("单块", "建筑", "复核", "报告"))
    required = required or (requested_review and "tinycd" in question.lower()
                            and not any(word in question for word in ("森林", "多算法", "多模型", "拼接")))
    missing = {BACKENDS[backend], "review_candidates", "stats_report"}.difference(tools)
    if required and missing:
        raise ValueError("建筑复核缺少工具：" + ", ".join(sorted(missing)))
    if not context or missing:
        if required:
            raise ValueError("建筑复核需要双期影像路径")
        return None
    try:
        ctx = json.loads(context)
    except (ValueError, TypeError):
        ctx = None
    paths = ctx.get("input_paths_on_server", ctx) if isinstance(ctx, dict) else None
    if not isinstance(paths, dict) or not all(paths.get(key) for key in ("image_before","image_after")):
        if required:
            raise ValueError("建筑复核需要双期影像路径")
        return None
    instructions = ("已指定单块建筑复核流程。" if required else SCOPE) + INTENT
    messages = [dict(role="system", content=instructions), dict(role="user", content=question)]
    for _ in range(2):
        reply = llm.chat(messages).strip()
        try:
            data = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
            if data is None:
                if required:
                    raise ValueError("本轮已明确要求单块建筑复核，请按原文返回合同。")
                return None
            mode = data["mask_policy"]
            quote = data["policy_quote"] = data.get("policy_quote") or ""
            alignment = data["alignment_quote"] = data.get("alignment_quote") or ""
            if mode == "retain":
                data["size"] = 16
            if not isinstance(alignment, str) or alignment not in question:
                raise ValueError("Alignment evidence must be an exact quotation")
            if data["repair"] not in ("match","inspect") or mode not in ("retain","adopt","supplement"):
                raise ValueError("Unknown policy")
            if type(data["size"]) is not int or not 1 <= data["size"] <= 65536:
                raise ValueError("Invalid region size")
            if mode != "retain":
                if not isinstance(quote, str) or not quote or quote not in question:
                    raise ValueError("Quote the complete mask instruction")
                threshold = rf"(?<![0-9]){data['size']}(?![0-9])"
                action = r"排除|去除|删除|过滤|剔除|去斑|remove|exclude" if mode == "adopt" else r"翻转|flip"
                if not re.search(threshold, quote) or not re.search(action, quote, re.I):
                    raise ValueError("Quote the requested candidate operation and its exact size threshold")
                sentence = question[:question.index(quote)].rsplit("。", 1)[-1] + quote
                if re.search(r"(不要|禁止|不允许|不授权|不得).{0,10}(采用|去斑|排除|去除|翻转)", sentence):
                    raise ValueError("A prohibition does not authorize candidate processing")
            # A negated statement is never independent confirmation.
            if alignment:
                statements = re.split(r"(?<=[。！？；;?\n])", question)
                statement = next((s for s in statements if alignment.rstrip("。；;").strip() in s), "")
                if (not re.search(r"已.{0,8}(对齐|配准)|像素一一对应|\b(aligned|co-registered)\b", alignment, re.I)
                        or not statement or re.search(r"未|无法|不能|没有|尚待|未经|如果|假设|若|是否|只有|请检查|[?？]|\b(not|if|unconfirmed)\b", statement, re.I)):
                    data["alignment_quote"] = ""
            data["exposure_reported"] = any(
                re.search(r"(曝光|亮度)(设置)?(异常|有问题)|过曝|欠曝", clause)
                and not re.search(r"没有|未发现|并无|如果|假设|若|如有|是否", clause)
                for clause in re.split(r"[，,。；;！？\n]", question)
            )
            data["backend"] = backend
            return data, dict(before=paths["image_before"], after=paths["image_after"])
        except (KeyError, TypeError, ValueError) as exc:
            last_error = str(exc)
            messages.extend([dict(role="assistant", content=reply), dict(role="user", content=str(exc))])
    raise ValueError("无法确认本轮建筑复核的任务合同：" + last_error)


class BuildingReview:
    def __init__(self, contract, pair, directory):
        self.contract = contract
        self.directory = directory
        self.summary = ""
        self.outcome = "running"
        self.facts = {}
        self.steps = self.route(pair)
        self.next = next(self.steps)

    def stop(self, reason):
        self.next = None
        self.outcome = "needs_review"
        self.summary = "停止自动处理，需人工确认。" + reason
        if self.facts.get("initial_mask"):
            self.summary += "\n初始变化掩膜：" + self.facts["initial_mask"]
        if self.facts.get("review_decision"):
            self.summary += "\n复核记录：" + self.facts["review_decision"]

    def observe(self, result):
        try:
            self.next = self.steps.send(result)
        except StopIteration:
            self.next = None

    def route(self, pair):
        grid = yield "grid_inspect", pair
        if not grid["same_grid_metadata"] or any(
            (grid[i]["width"], grid[i]["height"], grid[i]["bands"]) != (256,256,3)
            for i in ("before","after")
        ):
            self.facts["grid"] = {k: {field: grid[k][field] for field in ("width", "height", "bands")}
                                  for k in ("before", "after")}
            self.facts["inferred_pixels"] = 0
            sizes = [f"{grid[k]['width']}×{grid[k]['height']}，{grid[k]['bands']} 波段" for k in ("before", "after")]
            self.stop(f"T1 为 {sizes[0]}，T2 为 {sizes[1]}。本入口要求同网格、整块有效的 256×256 RGB。"
                      "请用模块一核对网格并准备带位置记录的图块。")
            return
        quality = yield "quality_inspect", pair
        if quality["heuristic_flags"]:
            exposure_flag = any(flag in ("after.low_mean_brightness", "after.high_mean_brightness")
                                for flag in quality["heuristic_flags"])
            if self.contract["repair"] != "match" or not (exposure_flag or self.contract["exposure_reported"]):
                self.stop("影像质量筛查触发 " + "、".join(quality["heuristic_flags"]) +
                          "。请核对对应时相的原图，再决定是否需要修复。")
                return
            fixed = yield "repair_match", dict(reference=pair["before"], source=pair["after"])
            pair = dict(before=pair["before"], after=fixed["image"])
            quality = yield "quality_inspect", pair
            if quality["heuristic_flags"]:
                self.stop("派生影像重检仍有质量告警：" + "、".join(quality["heuristic_flags"]) + "。")
                return
        aligned = yield "alignment_inspect", pair
        self.facts["alignment"] = {"observed": aligned["status"],
                                   "independent_evidence": self.contract["alignment_quote"]}
        if aligned["status"] == "misaligned":
            fixed = yield "alignment_register", pair
            self.facts["registration"] = fixed
            if fixed.get("status") not in ("registered","noop") or not fixed.get("coverage",{}).get("fully_valid"):
                self.stop("配准未得到全有效影像。有效区文件：" + str(fixed.get("valid_mask")))
                return
            pair = dict(before=pair["before"], after=fixed["aligned_image"])
            recheck = yield "alignment_inspect", pair
            if recheck["status"] != "aligned":
                self.stop("校正图的内容对齐重检未通过。")
                return
        elif aligned["status"] != "aligned" and not (
            aligned["status"] == "unknown" and self.contract["alignment_quote"]
        ):
            self.stop("对齐检查为 " + aligned["status"] + "。" + str(aligned.get("reason","")))
            return
        backend = self.contract.get("backend", "tinycd")
        self.facts["backend"] = backend
        result = yield BACKENDS[backend], dict(image_before=pair["before"], image_after=pair["after"])
        selected = result["mask_path"]
        self.facts["initial_mask"] = selected
        policy = self.contract["mask_policy"]
        args = dict(mask={"path":selected, "foreground":1}, fully_valid=True,
                    methods=[] if policy == "retain" else ["remove_specks"], size=self.contract["size"])
        review = yield "review_candidates", args
        self.facts["review_decision"] = review["decision"]
        specks = review["candidates"].get("remove_specks", {})
        if specks.get("removed", 0) > 0:
            if policy == "adopt":
                selected = str(Path(review["folder"])/specks["mask"])
                review = yield "review_candidates", dict(mask={"path":selected,"foreground":1}, fully_valid=True,
                    methods=["remove_specks"], size=args["size"], disposition="adopt",
                    reason=self.contract["policy_quote"], parent_decision=review["decision"])
                if review["candidates"]["remove_specks"]["edits"] != 0:
                    self.stop("候选复验尚有未解决的小斑块。")
                    return
            elif policy == "supplement":
                if backend != "tinycd":
                    self.stop("当前翻转补证工具仅支持 TinyCD。请人工复核所选后端的初始掩膜。")
                    return
                evidence = yield "review_flip_evidence", dict(**pair, out=str(self.directory/uuid4().hex))
                review = yield "review_candidates", dict(**args, probability=evidence["probability"],
                    peer={"path":evidence["peer"],"foreground":1}, disposition="pending",
                    reason="同模型翻转证据仍需独立人工复核。")
        self.facts["review_decision"] = review["decision"]
        self.facts["selected_mask"] = selected
        files = yield "stats_report", dict(request=dict(questions={"building":["pixels","regions"]},
            inputs={"building":dict(mask=selected, scheme="tinycd", fully_valid=True, decision=review["decision"])}))
        self.facts["report_files"] = files
        row = json.loads(Path(files["json"]).read_text(encoding="utf-8"))["building"]
        decision = json.loads(Path(review["decision"]).read_text(encoding="utf-8"))
        if row.get("review_decision") != decision or Path(row["mask"]) != Path(selected):
            raise ValueError("报告与本轮复核决定或所选 mask 不一致")
        if row["review_decision"]["disposition"] == "pending":
            self.stop("已记录可疑区域，统计文件标记为待人工复核。")
        else:
            self.outcome = "delivered"
            self.summary = (f"复核后的预测掩膜中，建筑变化 {row['pixels']['changed']} / {row['pixels']['valid']} 像素，"
                            f"占 {row['pixels']['share']:.2%}，共 {row['regions']['count']} 片。")
        if row.get("interpretation"):
            self.summary += "\n" + row["interpretation"]
        self.summary += f"\n对齐检查：{aligned['status']}。独立依据：{self.contract['alignment_quote'] or '无'}。"
        self.summary += f"\n实际检测后端：{backend}。统计报告的 tinycd 字段表示 0/1 标签编码。"
        self.summary += f"\nMarkdown: {files['markdown']}\nJSON: {files['json']}"
