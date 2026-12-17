"""A conservative second check on *what to do*, after selecting a topic.

Only OPS-06 leads to deletion instructions. Require a single, explicit,
supported request for that procedure; ambiguous language goes to a person.
"""
import re
import unicodedata

VERSION = "actions-v1"
ACTIONS = {
    "OPS-01": ("补交材料 / Upload", r"补交|补件|补充资料|上传|\bupload\b"),
    "OPS-02": ("查询进度 / Track", r"查|看|哪一步|进度如何|\b(?:check|track|view|see|status of)\b"),
    "OPS-03": ("更新联系方式 / Update", r"修改|更新|更改|换绑|变更|\b(?:update|change|replace)\b"),
    "OPS-04": ("下载表单 / Download", r"下载|\bdownload\b"),
    "OPS-05": ("导出回单 / Export", r"导出|下载|\b(?:export|download)\b"),
    "OPS-06": ("删除未提交的草稿 / Delete unsent draft", r"删除|丢弃|\b(?:delete|discard)\b"),
}
UNSUPPORTED = re.compile(
    r"收费|费用|免费|价格|花费|手续费|有效期|截止|格式|大小限制|谁可以|能否代|保证|承诺|多久"
    r"|\b(?:fees?|costs?|charge[sd]?|free|deadline|formats?|eligible|guarantee|price|limit)\b")
CONFLICT = re.compile(
    r"别|禁止|避免|防止|保留|恢复|取消|撤回|撤销|失败|并非|没想|不删|勿|而非"
    r"|\b(?:keep|avoid|prevent|stop|without|except|rather than|preserve|neither|nor)\b")
OTHER_ACTION = re.compile(
    r"删除|移除|解绑|替换|填写|签署|加快|加急|催办|更正|作废|注销|清空"
    r"|\b(?:delete|remove|discard|expedite|fill|edit|sign|erase|invalidate)\b")
DELETE_ZH = re.compile(
    r"(?:请问|请帮我|请|我想|我要|请告诉我|我该)?(?:怎么才能|怎么样|怎样|怎么|如何)?"
    r"(?:删除|丢弃)(?:我|我的|这个|这份|该)?(?:未提交的?|尚未提交的?)?草稿(?:呢|吗)?[?。!]*")
DELETE_EN = re.compile(
    r"(?:(?:how (?:can|do|should) i|how to|please|i want to|can i) )?"
    r"(?:delete|discard) (?:(?:an?|the|my|this) )?(?:unsent |unsubmitted )?draft[?.!]*")


def action_reason(question, source_id):
    if source_id not in ACTIONS:
        return "unsupported_operation"
    q = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    if UNSUPPORTED.search(q):
        return "unsupported_detail"
    if CONFLICT.search(q):
        return "operation_conflict"
    if source_id == "OPS-06":
        if re.search(r"已提交|已发送|已递交|\b(?:submitted|sent|published)\b", q):
            return "wrong_state"
        if not (DELETE_ZH.fullmatch(q.replace(" ", "")) or DELETE_EN.fullmatch(q)):
            return "delete_not_explicit"
        return None
    if OTHER_ACTION.search(q):
        return "operation_conflict"
    if source_id != "OPS-03" and re.search(r"更新|修改|更改|\b(?:change|update|replace)\b", q):
        return "operation_conflict"
    if not re.search(ACTIONS[source_id][1], q):
        return "unsupported_operation"
    return None
