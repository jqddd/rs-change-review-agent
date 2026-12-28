"""Resolve explicit task intent before selecting any tools or reading inputs."""

from dataclasses import dataclass
import re
import unicodedata

from agent_framework.vision_scene import TASKS


@dataclass(frozen=True)
class SceneIntent:
    status: str
    task_id: str | None
    route: str | None
    reason: str


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


_TASK_BY_GOAL = {
    _normalize(goal): task_id
    for task_id, name in TASKS.items()
    if task_id != "unknown"
    for goal in (task_id, name)
}

_BUILDINGS = r"(?:建筑物?|楼房|楼宇|房屋|房子|民房|厂房|\b(?:buildings?|houses?|housing)\b)"
_ROADS = r"(?:公路|道路|路面|路网|路段|\b(?:roads?|highways?)\b)"
_FOREST = r"(?:森林|林地|林区|林木|树木|树林|树冠|\b(?:forests?|woodland)\b)"
_DAMAGE = r"(?:受损|毁损|损毁|倒塌|坍塌|损坏|\b(?:damage|damaged|collapsed|collapse)\b)"

# The model handles paraphrase. These cues require positive evidence for what it proposes.
_TOPIC = {key: re.compile(pattern) for key, pattern in {
    "T01": _BUILDINGS,
    "T02": _ROADS,
    "T03": (r"(?:混合|综合)地物|(?:全部|所有|全)地物(?:的)?变化|"
            r"(?:全|所有|各种|各类|多种|多类)(?:地物|地表要素|地类).{0,15}(?:二值|合并|一起|合在|纳入)|"
            r"整体二值变化|只分变化和无变化|mixed (?:land cover|binary)"),
    "T04": (r"语义(?:级|地类)?(?:变化|转换|标签)|地类(?:转换|图|分类)|(?:地物)?类别(?:转换|转移)|"
            r"(?:原|前后)类别.{0,12}(?:新类别|目标类别|转移)|两期分类图|semantic (?:land cover|change)"),
    "T05": rf"{_FOREST}|毁林|\bdeforestation\b",
    "T06": (r"(?:农田|耕地|农业用地|耕作田块|农业田块|可耕作田地).{0,12}(?:变化|变动|改变|改动|增减|转变|转换|转建设|占用|不一样)|"
            r"(?:转变|转换).{0,5}耕地|(?:地表|土地)覆盖转换|cropland conversion|land cover conversion"),
    "T07": r"在线.{0,6}(?:监测|递推|跟踪)|递推更新|时序.{0,6}更新监测点|online .{0,25}monitoring",
    "T08": r"洪水|水体变化|淹没|\b(?:floods?|flooding)\b|water body changes",
    "T09": r"火烧(?:迹地|痕迹)|山火影响|燃烧指数|烧毁区|\bburn(?:ed areas| scars?)\b",
    "T10": r"滑坡|\blandslides?\b",
    "T11": (
        rf"毁损等级|{_BUILDINGS}.{{0,12}}{_DAMAGE}|{_DAMAGE}.{{0,8}}{_BUILDINGS}|\bstructural damage\b"
    ),
    "T12": r"sar\s*变化|sar.{0,15}(?:一般|通用).{0,8}变化|一般.{0,12}sar|(?:雷达|sar).{0,18}散射.{0,6}(?:变化|改变)|\bsar (?:general change|change detection|changes?)\b",
    "T13": r"异构.{0,8}(?:影像|变化)|heterogeneous image|"
           r"前(?:一景|期).{0,4}(?:sar.{0,8}后(?:一景|期).{0,4}光学|光学.{0,8}后(?:一景|期).{0,4}sar)",
    "T14": (r"城市(?:地物)?变化|urban change|(?:多光谱|(?:13|十三)个?波段).{0,16}(?:城市|城区).{0,24}变化|"
            r"(?:城市|城区).{0,12}(?:多光谱|(?:13|十三)个?波段).{0,20}变化"),
    "T15": r"高光谱|光谱向量变化|hyperspectral",
    "T16": r"断点(?:检测)?|回顾性.{0,8}季节拟合|historical .{0,20}breakpoints",
    "T17": (r"几何距离变化|三维.{0,8}几何变化|point cloud.{0,12}geometric changes|"
            r"点云(?:的)?(?:几何)?变化|点云.{0,20}(?:显著|m3c2).{0,8}变化|"
            r"(?:点云|激光扫描).{0,22}(?:最近邻|最近点|有符号|无符号).{0,4}距离"),
    "T18": r"开放(?:类别|词汇)变化|类无关变化(?:区域)?候选|(?:点击位置|点选位置|提示点).{0,8}变化候选|open category change candidates|class.agnostic change candidates",
}.items()}

_ACTION = re.compile(
    r"在线跟踪|"
    r"比较|检测|提取|计算|统计|测量|生成|查询|标出|圈出|出图|"
    rf"变化|变动|转换|增减|新增|新建|盖了|修了|拆除|损失|扩建|{_DAMAGE}|砍伐|砍掉|毁林|"
    r"识别|监测|估算|判断|哪里|哪些地方|哪些房|分割|标明|区分|分开|改变|找出|初始化|递推|分段|断点|"
    r"\b(?:detect|identify|analy[sz]e|monitor(?:ing)?|check|look for|map|changes?|conversion|"
    r"loss|deforestation|breakpoints?|measure|calculate|built|newly built)\b"
)
_CHANGE = re.compile(
    r"变化|变动|变过|变了|改变|转变|改动|差异|不一样|不同了|增减|新增|新建|改建|盖了|修了|拆除|消失|损失|扩建|砍伐|砍掉|毁林|"
    r"\b(?:changes?|additions?|removals?|demolished|built|loss|deforestation|cleared)\b"
)
_OTHER_GOAL = re.compile(
    r"(?:描述|统计|测量|提取|返回|分析|检测|计算).{0,10}(?:云量|云覆盖|云层|坐标系|经纬度|影像坐标|水质)|"
    r"(?:云|云层|水质)(?:检测|监测|分析)|"
    r"(?:解释|介绍|说明).{0,24}(?:工具|模型|算法)(?:的)?(?:工作原理|原理|用法)|"
    r"列出.{0,24}(?:工具|模型|算法)(?:清单|名称)|"
    r"\b(?:explain|describe|list)\b.{0,30}\b(?:tool|model|algorithm|workflow)\b.{0,12}\b(?:works?|usage|names?)\b|"
    r"\b(?:describe|measure|detect|identify|calculate|report)\b.{0,18}"
    r"\b(?:clouds?|cloud cover|coordinates?|longitude|latitude|water quality)\b"
)
_NEGATION = (
    r"(?:(?:既|也|并)?(?:不想|不要|不用|不需要|不要求|不考虑|不关注|不准|不允许|不能|不做|不是|不指定|不分析|不检测)|"
    r"不推断|不把|不限于|没有|无须|无需|禁止|排除|忽略|跳过|别|do not\b|don’t\b|don't\b|no\b|"
    r"而非|without\b|exclude\b|ignore\b|not\b(?!\s+only)|rather than\b)"
)
_NEGATIVE_CLAUSE = re.compile(rf"^(?:请|请勿|please\s+)?\s*{_NEGATION}|^请勿")
_CLAUSE = re.compile(
    rf"\s*[,;:.!?。！？]\s*|\s*(?:但|而是|\bbut\b)\s*|(?:并|且|\band\b)\s*(?={_NEGATION})"
    r"|(?=而非|也不是|也不做|也不检测|\b(?:without|rather than|do not|not(?!\s+only))\b)"
)
_BACKGROUND = re.compile(
    r"^(?:已(?:有|提供)|我(?:有|只有|只提供)|这是|清单(?:中|给出)|双期.{0,12}都已准备|"
    r"(?:灾前后|两期|这两期|该|这个)?(?:影像|图像|图片|场景|研究区|区域)(?:中|内|里)?(?:有|含有|包含|存在)|"
    r"(?:(?:the|these|both|two) )?(?:images?|scene|area) (?:contains?|includes?|shows?|has|have)\b)"
)
_LOCATIVE = re.compile(
    rf"(?:在)?(?:{_BUILDINGS}|{_ROADS}|{_FOREST})(?:区)?"
    r"(?:旁边?|附近|周边|边缘|沿线|里|中|内)(?:的|(?=\s*(?:仅|只|请|检测|提取|分析|发生|出现|地物|气象|气候|气温)))"
    r"|\b(?:in the|(?:near|within|beside|next to|alongside)(?: the)?) "
    rf"(?:{_BUILDINGS}|{_ROADS}|{_FOREST}|building areas?)\b"
)
_UNSUPPORTED = re.compile(
    rf"树种|(?:每栋|逐栋|按栋).{{0,12}}(?:体积|高度)|(?:拆除|建筑)体积|{_ROADS}.{{0,8}}(?:长度|里程)|"
    rf"(?:长度|里程|length of|mileage of).{{0,12}}{_ROADS}|{_ROADS} (?:length|mileage)\b|"
    r"(?:区分|判断|判定).{0,24}新增.{0,12}拆除|"
    r"\b(?:tree species|(?:building|demolition) volume|volume of (?:every|each) building)\b"
)
_TASK_ID = re.compile(r"(?<![a-z0-9_])t[0-9]{2,3}(?![a-z0-9_])")
_BUILDING_CHANGE = re.compile(rf"{_BUILDINGS}(?:的)?变化|\bbuilding changes?\b")
_SEPARATE_TARGETS = re.compile(
    r"(?:分别|各自).{0,20}(?:出图|生成|掩膜|报告|分析|检测)|(?:各出|各给|各生成).{0,12}(?:掩膜|报告|变化图)|"
    r"\bseparately\b.{0,30}\b(?:detect|analy[sz]e|masks?|maps?|report)\b"
)
_FOLLOW_UP = re.compile(r"^(?:再|另外|另行|还要|同时)|^(?:then|also|separately)\b")
_UNCLEAR_GOAL = re.compile(
    r"不确定(?:要|想|该)?(?:检测|分析|看|做)(?:什么|哪个|哪种|哪项)|"
    r"\b(?:unsure|not sure) (?:what|which) (?:task|change|to detect)\b"
)
_BURN_INDEX = re.compile(r"\bdnbr\b|燃烧指数(?:差值?|差异)")
_NO_EXECUTION = re.compile(
    r"(?:不要|不用|不必|无需|不得|不允许|请勿|禁止|不)(?:再|重新|实际|真正|执行任何)?"
    r"(?:重跑|运行|执行|启动|调用|使用|检测|分析|推理)(?:\s*(?:任何)?(?:模型|工具|任务|检测|(?:变化|变更)检测|t[0-9]{2}))?"
    r"(?=\s*(?:[,;:.!?。！？]|$))|"
    r"(?:不要|不用|不必|无需|请勿|禁止)(?:实际|重新)?(?:做|开展)?(?:变化|变更)检测"
    r"(?=\s*(?:[,;:.!?。！？]|$))|"
    r"\b(?:do not|don't|don’t|never|no need to)\s+(?:actually\s+|re[- ]?)?"
    r"(?:run|execute|rerun|re-run|invoke|start|perform)(?:\s+(?:any|the|a))?"
    r"(?:\s+(?:change detection|detection|processing|(?:tool|model|task)|t[0-9]{2}))?(?=\s*(?:[,;:.!?]|$))"
)
_TASK_INFO = re.compile(
    r"(?:输入|参数|数据|影像)(?:的)?(?:要求|条件|格式|规格)|(?:已生成|既有|现有|之前|上一轮)的?(?:结果|报告|输出)|"
    r"(?:结果|报告)(?:的)?摘要|(?:解释|介绍|说明)\s*t[0-9]{2}\s*(?:是什么|的作用|怎么用)|"
    r"\b(?:what|which)\b.{0,30}\b(?:inputs?|formats?|requirements?|parameters?)\b|"
    r"\b(?:inputs?|formats?|requirements?|parameters?)\b.{0,24}\b(?:required|needed|supported)\b|"
    r"\b(?:summari[sz]e|summary of|show)\b.{0,28}\b(?:generated|existing|previous|completed)\b.{0,16}"
    r"\b(?:results?|reports?|outputs?)\b"
)


_EXPLANATION = re.compile(
    r"^(?:请问|请解释|我想知道)?(?:为什么|为何|如何|怎样|怎么)(?:要|需要|才能|做|进行|检测|识别|判断|使用|对比|分析|提取)"
)


def positive_clauses(question: str) -> list[str]:
    """Keep operation and product hints scoped to affirmative parts of the request."""
    return [part for part in _CLAUSE.split(_normalize(question))
            if part and not _NEGATIVE_CLAUSE.match(part)]


def requires_crop_probabilities(question: str) -> bool:
    """An explicit request for a probability product cannot become a binary RGB job."""
    return any(re.search(r"(?:逐类|各类|类别|土地覆盖|地表覆盖|作物|耕地|农田).{0,8}概率|概率.{0,12}(?:转换|转移)", part)
               for part in positive_clauses(question))


def _product_context(clauses):
    """Check explicit products split across affirmative clauses, never a bare 'change'."""
    text = " ".join(clauses)
    tasks = set()
    if (re.search(r"多光谱|(?:13|十三)个?波段", text) and re.search(r"城市|城区", text)
            and _CHANGE.search(text)):
        tasks.add("T14")
    if re.search(r"地类分类|前后类别|(?:前后|两期).{0,9}(?:地类|地表类别|分类图)|地类转移|"
                 r"土地利用类型.{0,15}两期分类|(?:原来|之前|前期|原有)的?类别.{0,25}(?:现在|之后|后期|目标)的?类别|"
                 r"(?:地物|地表|地类).{0,16}(?:类型|类别).{0,15}转移图", text):
        if re.search(r"变化|变动|转换|转移|转成", text):
            tasks.add("T04")
    if _CHANGE.search(text) or re.search(r"(?:上次|前期|之前)不同", text):
        if re.search(r"(?:所有|全部|各类|各种)(?:的)?(?:像素|类型|地物|地类|地表目标).{0,15}(?:合并|合在|一起|统一)|"
                     r"(?:所有|全部|一切)(?:的)?变化.{0,18}(?:合并|二值|统一)|"
                     r"(?:不限(?:定)?对象|全图|整幅影像).{0,20}(?:合并|统一|二值)|"
                     r"地物.{0,20}变化类型(?:不用|不必|无需)", text):
            tasks.add("T03")
        for task, pattern in (("T02", _ROADS), ("T05", _FOREST), ("T06", r"农田|耕地|农业田块")):
            if re.search(r"(?:关注|只看|主要看|核查|对比|比较|对照).{0,12}(?:" + pattern + r")", text):
                tasks.add(task)
    return tasks


def _merged_binary(text, positive):
    """Several named examples can describe a single binary foreground."""
    if not _CHANGE.search(positive) or _TASK_ID.search(text) or re.search(r"分别|各自|各出|各给", positive):
        return False
    if re.search(r"变化.{0,3}总范围", positive) and re.search(r"(?:无需|不用|不必)区分各类地物", text):
        return True
    if not re.search(r"(?:合并|统一|一张|单张).{0,16}(?:二值|不区分类别)", positive):
        return False
    examples = sum(bool(re.search(p, positive)) for p in (
        _BUILDINGS, _ROADS, _FOREST, r"植被|草地", r"水边|水域", r"耕地|农田"))
    return examples >= 2 and bool(re.search(r"不区分(?:类别|地类)|都算|所有地物|各类地物|合并成", positive))


def _question_tasks(question: str) -> tuple[set[str], str | None]:
    text = _normalize(question).strip(" .!?。！？")
    if text in _TASK_BY_GOAL:
        return {_TASK_BY_GOAL[text]}, None
    if _NO_EXECUTION.search(text) or _EXPLANATION.match(text) or (_TASK_ID.search(text) and _TASK_INFO.search(text)):
        return set(), "execution_not_requested"
    if _UNCLEAR_GOAL.search(text):
        return set(), "single_supported_task_unclear"
    tasks = set()
    positive = []
    burn_index_excluded = False
    open_masks = bool(re.search(r"(?:不指定|没有指定|不限)(?:地物|目标)?类别", text)
                      and re.search(r"(?:全图|整幅图|全幅).{0,18}变化(?:目标|候选)", text)
                      and re.search(r"各候选掩膜|分别给出掩膜|逐个掩膜", text))
    for clause in _CLAUSE.split(text):
        if _NEGATIVE_CLAUSE.match(clause):
            burn_index_excluded |= bool(_BURN_INDEX.search(clause))
            continue
        if _BACKGROUND.match(clause):
            continue
        if _SEPARATE_TARGETS.search(clause) and not (open_masks and re.fullmatch(r"分别给出掩膜", clause)):
            return set(), "multiple_task_targets"
        clause = _LOCATIVE.sub("", clause)
        positive.append(clause)
        if _UNSUPPORTED.search(clause) or _OTHER_GOAL.search(clause):
            return set(), "requested_output_unavailable"
        codes = {match.group().upper() for match in _TASK_ID.finditer(clause)}
        if not codes <= TASKS.keys():
            return set(), "invalid_task_reference"
        tasks.update(codes)
        if not _ACTION.search(clause) and not _CHANGE.search(clause):
            continue
        topics = {task for task, pattern in _TOPIC.items() if pattern.search(clause)}
        # T07 initialization and update are two operations of a single monitoring task.
        if tasks and topics - {"T07"} and _FOLLOW_UP.match(clause):
            # A building damage map and its damage grades belong to one T11 request.
            if not (tasks == {"T11"} and "T11" in topics and topics <= {"T01", "T11"}
                    and not _BUILDING_CHANGE.search(clause)):
                return set(), "multiple_task_targets"
        if not _CHANGE.search(clause):
            topics.difference_update(("T01", "T02", "T05"))
        if "T11" in topics and not _BUILDING_CHANGE.search(clause):
            topics.discard("T01")
        tasks.update(topics)
    if burn_index_excluded and "T09" in tasks:
        return set(), "requested_output_unavailable"
    context = _product_context(positive)
    if open_masks and any(re.search(r"变化(?:目标|候选)", c) for c in positive):
        tasks.add("T18")
    if tasks <= {"T01", "T02", "T05", "T06", "T03"} and _merged_binary(text, " ".join(positive)):
        tasks = {"T03"}
    if not tasks or "T04" in context:
        tasks.update(context)
    return tasks, None


def resolve_scene_intent(question: str, *, proposed_task_id: str | None = None) -> SceneIntent:
    """Route a single explicit task and verify any model proposal against the question."""
    if proposed_task_id == "unknown":
        return SceneIntent("needs_clarification", None, None, "model_requested_clarification")
    if proposed_task_id is not None and (
        not isinstance(proposed_task_id, str) or proposed_task_id not in TASKS
    ):
        return SceneIntent("needs_clarification", None, None, "invalid_task_proposal")
    tasks, reason = _question_tasks(question) if isinstance(question, str) else (set(), None)
    if not tasks:
        return SceneIntent("needs_clarification", None, None, reason or "single_supported_task_unclear")
    if len(tasks) > 1:
        return SceneIntent("needs_clarification", None, None, "multiple_task_targets")
    task_id = next(iter(tasks))
    if proposed_task_id is not None and proposed_task_id != task_id:
        return SceneIntent("needs_clarification", None, None, "task_proposal_mismatch")
    return SceneIntent("resolved", task_id, "scene_c" if task_id == "T01" else "legacy", "explicit_task")
