"""Image-only scene triage pilot, separate from execution and model routing."""
import base64
import hashlib
import json
from pathlib import Path

SCENES = ('built_up', 'forest', 'cropland', 'water_wetland', 'bare_ground', 'mixed', 'unknown')
TASKS = {
    'T01': '建筑变化', 'T02': '道路变化', 'T03': '混合地物二值变化', 'T04': '语义地类变化',
    'T05': '森林变化', 'T06': '耕地/土地覆盖转换', 'T07': '农业在线点时序监测',
    'T08': '洪水/水体变化', 'T09': '火烧迹地', 'T10': '滑坡', 'T11': '建筑毁损',
    'T12': '一般SAR变化', 'T13': '异构影像变化', 'T14': '多光谱城市变化',
    'T15': '高光谱变化', 'T16': '历史点时序断点', 'T17': '三维点云几何变化',
    'T18': '开放类别变化候选', 'unknown': '无法确定任务',
}
SYSTEM = '''你是遥感双期影像的视觉分诊助手。只依据本次实际提供的图像及显示方式说明，
不要猜测文件名、数据集、传感器、地理地点或用户未说明的检测目标。没有图像就明确不能看图判断。
区分可观察场景和任务：城市里同时可能有建筑、道路、植被，看到建筑不代表用户一定要检测建筑。
给出不超过3个有视觉依据的候选任务，允许unknown，必要时说明仍需用户明确关注对象。
只看预览不能验证光谱、SAR物理量、配准、完整波段或可运行模型条件；不要声称工具已执行。
两幅完全一样时标记same；外观亮度/季节变化不能直接等同真实地物变化。不要强行解释灾害原因。
场景标签仅选：built_up(建筑/城镇)、forest(林地)、cropland(耕地)、water_wetland(水域湿地)、
bare_ground(裸地)、mixed(混合)、unknown。任务选项如下：TASK_OPTIONS。
只输出一个JSON对象，字段：
scene(上述一个标签), visible_objects(中文字符串数组), candidate_tasks(任务ID数组，1至3项，最可能在前),
change_assessment(same/visible_change/uncertain/not_available),
needs_user_goal(布尔值), confidence(0至1，只是自报分值不是标定概率),
reason(简短中文视觉依据), missing_information(中文字符串数组)。'''.replace('TASK_OPTIONS', json.dumps(TASKS, ensure_ascii=False))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def messages_for(case, root, *, omit_images=False):
    """Allowlist model-visible fields. References, IDs and paths never enter text."""
    content = [{'type': 'text', 'text': '请观察并判断场景和可能的分析任务。未指定用户目标。\n显示方式：' + case['display_note']}]
    if omit_images:
        content.append({'type': 'text', 'text': '本条没有提供任何图片，请按缺图情况回答。'})
    else:
        for role in ('before', 'after'):
            source = case['images'][role]
            path = Path(root) / source['path']
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != source['sha256']:
                raise ValueError('Frozen image checksum changed')
            if not payload.startswith(b'\x89PNG\r\n\x1a\n') or len(payload) > 8*1024**2:
                raise ValueError('Expected bounded prepared PNG')
            content.append({'type': 'text', 'text': 'T1（较早）' if role=='before' else 'T2（较晚）'})
            content.append({'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,'+base64.b64encode(payload).decode('ascii'), 'detail': 'high'}})
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}]


def parse_prediction(text):
    # A malformed response is a failure, never silently converted to a pass.
    text = text.strip()
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()
    data = json.loads(text)
    if not isinstance(data, dict) or data.get('scene') not in SCENES:
        raise ValueError('Invalid scene')
    tasks = data.get('candidate_tasks')
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 3 or any(t not in TASKS for t in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError('Invalid candidate tasks')
    if data.get('change_assessment') not in ('same','visible_change','uncertain','not_available'):
        raise ValueError('Invalid change assessment')
    if type(data.get('needs_user_goal')) is not bool:
        raise ValueError('Invalid needs_user_goal')
    if type(data.get('confidence')) not in (int,float) or not 0 <= data['confidence'] <= 1:
        raise ValueError('Invalid confidence')
    for field in ('visible_objects','missing_information'):
        if not isinstance(data.get(field), list) or any(not isinstance(s,str) for s in data[field]):
            raise ValueError('Invalid text array')
    if not isinstance(data.get('reason'), str) or not data['reason'].strip():
        raise ValueError('Missing reason')
    return data


def score(case, prediction):
    reference = case.get('reference', {})
    tasks = prediction['candidate_tasks']
    return {
        'scene_matches_reviewer': prediction['scene'] in reference.get('acceptable_scenes', []),
        'source_task_top1': tasks[0] == case['source_task'],
        'source_task_top3': case['source_task'] in tasks,
        'visual_task_top1': tasks[0] in reference.get('acceptable_primary_tasks', []),
        'same_control_pass': prediction['change_assessment']=='same' if case.get('kind')=='same_pair' else None,
    }
