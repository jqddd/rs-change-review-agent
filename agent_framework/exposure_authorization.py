"""Find the customer's affirmative authorization for a pre-detection radiometric repair."""
import re


def awaiting_input_approval(question):
    approver = r"(?:我方|我本人|本人|我|客户|用户|人工|负责人|审核员|委托方|甲方)"
    approval = r"(?:确认|签批|签字|批准|同意|审批|授权)"
    qualifiers = r"(?:的|先|再|再次|另行|书面|正式|明确|亲自|重新|最终|二次)*"
    by_person = approver + qualifiers + approval
    pending = (r"(?:须|需|必须|要先|先请|先向|先征得|先经|等待|等到|等|待|仅当|只有|若|如果|取得|获得)"
               r".{0,10}(?:" + by_person + "|(?:书面|二次)(?:书面)?" + approval + ")"
               + "|" + by_person + r"(?:之后|以后|后|前|才|方可)"
               + r"|(?:签批|签字|审批|书面确认)(?:通过)?后(?:才|方|再)"
               + r"|(?:先问|先询问)(?:过)?(?:我|客户|用户)")
    for clause in re.split(r"[，,。；;！？?\n]", question):
        if not re.search(pending, clause):
            continue
        non_input = re.search(r"掩膜|候选|统计报告|交付报告|误报|漏报|配准|对齐", clause)
        if not non_input or re.search(r"曝光|亮度|辐射|预处理|输入修复|修复(?:原图|输入|影像)", clause):
            return True
    return False


def repair_quote(question):
    if awaiting_input_approval(question):
        return ""
    quote = ""
    condition_start = None
    for match in re.finditer(r"[^，,。；;！？?\n]+", question):
        clause = match.group().strip()
        boundary = question[match.end():match.end()+1]
        input_operation = re.search(r"修复|匹配|校正|纠正|预处理|(?:改动|修改|调整|改变|动|处理)(?:输入|原始?影像|原图|图像|影像|亮度|曝光)|修复授权", clause)
        prohibition = re.search(r"不要|禁止|不允许|不授权|未授权|不得|不准|不能|不可|不许|撤回|取消|暂缓|先不|勿|别(?:再|做|动|改)|未经授权|不(?:做|修复|校正|匹配|改动)|只(?:做|允许)?检查", clause)
        other_target = re.search(r"掩膜|候选|报告|几何|对齐|配准|伪变化|误报|漏报", clause)
        explicit_input = re.search(r"输入|原图|影像|曝光|辐射|亮度",clause)
        if prohibition and (input_operation or "只" in clause) and (not other_target or explicit_input):
            quote = ""
        elif not other_target and not re.search(r"是否|能否|可否|吗|么", clause) and boundary not in ("?","？"):
            directive = re.search(r"(?:请|先|允许|同意|授权|可以|执行|做|采用|进行).{0,14}(?:修复|匹配|校正|纠正|预处理)", clause)
            if directive and condition_start is not None:
                quote = question[condition_start:match.end()].strip()
            elif directive and (re.search(r"曝光|亮度|直方图|辐射",clause) or
                    re.search(r"(?:允许|同意|授权|可以)(?:必要时|适当|一次|做|进行|针对异常)*的?(?:修复|预处理)",clause)):
                quote = clause
        condition_start = None
        if (boundary in ("，", ",") and not other_target and not prohibition
                and not re.search(r"猜测|可能|也许|不支持|没有|未|不足",clause)
                and re.search(r"(?:若|如果|当|如有|仅当|只有).{0,8}(?:工具|质检|检查|实测|测量)", clause)
                and re.search(r"(?:证据|检查|质检|实测|测量).{0,10}(?:支持|证实|确认|发现|表明|显示).{0,8}(?:修复|预处理|曝光|亮度)",clause)):
            condition_start = match.start()
    return quote
