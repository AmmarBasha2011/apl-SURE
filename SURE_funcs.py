"""مولّد تلقائياً — مكتبة SURE لـ APL.

مكتبة SURE للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية SURE، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

SURE_FUNCS = {
    "مكتبة_كوديبوك_كوديبوك_بروسيس_مقطع": "SURE.codebook.codebook.process_chunk",
    "مكتبة_كوديبوك_كوديبوك_ديستانك_إلى_سوفتماكس_ويغتس": "SURE.codebook.codebook.distance_to_softmax_weights",
    "مكتبة_كوديبوك_كوديبوك_قسّم_يفينلي": "SURE.codebook.codebook.split_evenly",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_اجريجات": "SURE.codebook.codebook.codebook_aggregate",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_بوتستراب_سكيتش": "SURE.codebook.codebook.codebook_bootstrap_sketch",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_بوتستراب_سكيتش_باراليل": "SURE.codebook.codebook.codebook_bootstrap_sketch_parallel",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_جينيرات": "SURE.codebook.codebook.codebook_generate",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_سكيتش": "SURE.codebook.codebook.codebook_sketch",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_سوماريز": "SURE.codebook.codebook.codebook_summarize",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_سوماريز_2": "SURE.codebook.codebook.codebook_summarize_",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_عينة": "SURE.codebook.codebook.codebook_sample",
    "مكتبة_كوديبوك_كوديبوك_كوديبوك_ويغتس": "SURE.codebook.codebook.codebook_weights",
    "مكتبة_كوديبوك_كوديبوك_ويغتيد_عينة": "SURE.codebook.codebook.weighted_sample",
    "مكتبة_وتيلس_كوستوم_ملب_MLP": "SURE.utils.custom_mlp.MLP",
    "مكتبة_وتيلس_كوستوم_ملب_MLP_فوروارد": "SURE.utils.custom_mlp.MLP.forward",
    "مكتبة_وتيلس_كوستوم_ملب_استدعاء_ن_وب": "SURE.utils.custom_mlp.call_nn_op",
    "مكتبة_وتيلس_كوستوم_ملب_قائمة_اوت_مودول": "SURE.utils.custom_mlp.ListOutModule",
    "مكتبة_وتيلس_كوستوم_ملب_قائمة_اوت_مودول_فوروارد": "SURE.utils.custom_mlp.ListOutModule.forward",
    "مكتبة_وتيلس_كوستوم_ملب_كونكات_مودول": "SURE.utils.custom_mlp.ConcatModule",
    "مكتبة_وتيلس_كوستوم_ملب_كونكات_مودول_فوروارد": "SURE.utils.custom_mlp.ConcatModule.forward",
    "مكتبة_وتيلس_كوستوم_ملب_يكسب": "SURE.utils.custom_mlp.Exp",
    "مكتبة_وتيلس_كوستوم_ملب_يكسب_فوروارد": "SURE.utils.custom_mlp.Exp.forward",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي": "SURE.utils.queue.PriorityQueue",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_احذف": "SURE.utils.queue.PriorityQueue.remove",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_اطّلع": "SURE.utils.queue.PriorityQueue.peek",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_بوت": "SURE.utils.queue.PriorityQueue.put",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_جلب": "SURE.utils.queue.PriorityQueue.get",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_حدّث": "SURE.utils.queue.PriorityQueue.update",
    "مكتبة_وتيلس_كويوي_بريوريتي_كويوي_هل_يمبتي": "SURE.utils.queue.PriorityQueue.is_empty",
    "مكتبة_وتيلس_وتيلس_بريتي_برينت": "SURE.utils.utils.pretty_print",
    "مكتبة_وتيلس_وتيلس_تينسور_إلى_نومبي": "SURE.utils.utils.tensor_to_numpy",
    "مكتبة_وتيلس_وتيلس_جد_بارتيتيونس_جريدي": "SURE.utils.utils.find_partitions_greedy",
    "مكتبة_وتيلس_وتيلس_كوستوم_داتاسيت": "SURE.utils.utils.CustomDataset",
    "مكتبة_وتيلس_وتيلس_كوستوم_داتاسيت_2": "SURE.utils.utils.CustomDataset2",
    "مكتبة_وتيلس_وتيلس_كوستوم_داتاسيت_3": "SURE.utils.utils.CustomDataset3",
    "مكتبة_وتيلس_وتيلس_كوستوم_داتاسيت_4": "SURE.utils.utils.CustomDataset4",
    "مكتبة_وتيلس_وتيلس_كوستوم_مولتي_وميكس_داتاسيت": "SURE.utils.utils.CustomMultiOmicsDataset",
    "مكتبة_وتيلس_وتيلس_كوستوم_مولتي_وميكس_داتاسيت_2": "SURE.utils.utils.CustomMultiOmicsDataset2",
    "مكتبة_وتيلس_وتيلس_كوستوم_مولتي_وميكس_داتاسيت_3": "SURE.utils.utils.CustomMultiOmicsDataset3",
    "مكتبة_وتيلس_وتيلس_كوستوم_مولتي_وميكس_داتاسيت_4": "SURE.utils.utils.CustomMultiOmicsDataset4",
    "مكتبة_وتيلس_وتيلس_كولورس": "SURE.utils.utils.Colors",
    "مكتبة_وتيلس_وتيلس_كونفيرت_إلى_تينسور": "SURE.utils.utils.convert_to_tensor",
    "مكتبة_وتيلس_وتيلس_موف_إلى_ديفيك": "SURE.utils.utils.move_to_device",
}

SURE_CONSTS = {
    "مكتبة_وتيلس_وتيلس_كولورس_BLUE": "SURE.utils.utils.Colors.BLUE",
    "مكتبة_وتيلس_وتيلس_كولورس_CYAN": "SURE.utils.utils.Colors.CYAN",
    "مكتبة_وتيلس_وتيلس_كولورس_GREEN": "SURE.utils.utils.Colors.GREEN",
    "مكتبة_وتيلس_وتيلس_كولورس_RED": "SURE.utils.utils.Colors.RED",
    "مكتبة_وتيلس_وتيلس_كولورس_RESET": "SURE.utils.utils.Colors.RESET",
    "مكتبة_وتيلس_وتيلس_كولورس_WHITE": "SURE.utils.utils.Colors.WHITE",
    "مكتبة_وتيلس_وتيلس_كولورس_ماجينتا": "SURE.utils.utils.Colors.MAGENTA",
    "مكتبة_وتيلس_وتيلس_كولورس_يلو": "SURE.utils.utils.Colors.YELLOW",
}

IMPORT_MODULES = ['SURE', 'SURE.SURE', 'SURE.codebook.codebook', 'SURE.utils.custom_mlp', 'SURE.utils.queue', 'SURE.utils.utils']
IMPORT_CHECK = r"(?<![\w.])(?:SURE)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

SURE_HELP = [
    "# SURE - مكتبة SURE للغة APL",
]

_SURE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _SURE_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in SURE_CONSTS:
        return SURE_CONSTS[word]
    if word in SURE_FUNCS:
        return SURE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def SURE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _SURE_TOKEN.sub(_SURE_replace, text)
