import re
import string


def daily_omni(text, options):
    text = text.strip()
    if text and text[0] in "ABCD":
        return text[0]
    m = re.search(r"\b([ABCD])\b", text)
    return m[1] if m else ""


def _first_letter(text, prefixes):
    text = text.strip()
    for prefix in prefixes:
        text = text.replace(prefix, "")
    m = re.search(r"[ABCD]", text)
    return m[0] if m else ""


def worldsense(text, options):
    return _first_letter(text, (
        "The best answer is", "The correct answer is", "The answer is", "The answer",
        "The best option isThe correct option is", "Best answer:Best option:", "Answer:", "Option:"))


def videomme(text, options):
    return _first_letter(text, (
        "The best answer is", "The correct answer is", "The answer is", "The answer",
        "The best option isThe correct option is", "Best answer:Best option:"))


def omnivideobench(text, options):
    text = text.strip().lower()
    m = re.search(r"/box\{([^}]+)\}", text)
    text = m[1] if m else text
    text = text[0] if text[1:2] == "." else text
    text = " ".join(text.translate(str.maketrans("", "", string.punctuation)).split()).upper()
    return text if text in "ABCD" else ""


def avut(text, options):
    text = text.strip().upper()
    return text[:1]


def _normalize(text):
    return " ".join(text.casefold().strip().strip(".。!！ ").split())


def _matches(text, options):
    return [k for k, v in options.items() if _normalize(text) == _normalize(v)]


def _answer_field(clean, options):
    tags = re.findall(r"<answer>(.*?)</answer>", clean, re.I | re.S)
    whole = False
    if tags:
        text = tags[-1].strip()
    else:
        markers = list(re.finditer(
            r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\d+[.)][ \t]*)?"
            r"(?:final[ \t]+)?answer(?:[ \t]+is)?[ \t]*(?::|：|(?=\n|$))[ \t]*", clean))
        markers += re.finditer(
            r"(?im)^[ \t]*(?:(?:therefore|thus|so),?[ \t]+)?(?:the[ \t]+)?"
            r"(?:correct|final|best)[ \t]+(?:answer|option|choice)[ \t]*(?:is[ \t]*)?[:：]?[ \t]*", clean)
        whole = not markers
        text = clean if whole else clean[max(markers, key=lambda m: m.start()).end():].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or (whole and len(lines) > 1):
        return None, False
    line, letters = lines[0].strip("` "), "".join(options)
    if not whole:
        labels = list(re.finditer(
            rf"(?:^|\n|[:：])[ \t]*(?:[Oo]ption\s+|[Cc]hoice\s+)?"
            rf"(?:\(([{letters}])\)|\[([{letters}])\]|([{letters}])[.:：)])\s*", text))
        if len({next(filter(None, m.groups())) for m in labels}) > 1:
            return None, False
        if labels:
            line = text[labels[-1].start():].lstrip("\n:： \t").splitlines()[0].strip("` ")
    exact = _matches(line, options)
    if exact:
        return exact[0], False
    if re.search(rf"\b(?:or|and)\s+[([]?[{letters}]\b|[{letters}]\s*/\s*[{letters}]", line):
        return None, False
    single = re.fullmatch(rf"[([]?([{letters}])[)\].。!！]?", line, re.I)
    if single:
        return single[1].upper(), False
    label = re.match(rf"^(?:[Oo]ption\s+|[Cc]hoice\s+)?(?:\(([{letters}])\)|\[([{letters}])\]|([{letters}])[.:：)])\s*", line)
    if label:
        letter = next(filter(None, label.groups()))
        tail = _matches(line[label.end():], options)
        return (None, True) if tail and letter not in tail else (letter, False)
    return None, False


def _final_section(clean, options):
    answer, conflict = _answer_field(clean, options)
    if answer or conflict:
        return answer
    starts = [m.end() for m in re.finditer(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\d+[.)][ \t]*)?"
        r"(?:<answer>[ \t]*)?(?:provide[ \t]+your[ \t]+)?(?:final[ \t]+)?"
        r"answer[ \t]*(?::|：|(?=\n|$))[ \t]*", clean)]
    starts += [m.end() for m in re.finditer(r"<answer>", clean, re.I)]
    if not starts:
        return None
    text, letters = clean[max(starts):].split("</answer>")[0].strip(), "".join(options)
    if re.search(rf"(?:^|\b(?:is|answer|option|choose)\s*:?\s*)[{letters}]\s+(?:or|and)\s+[{letters}]\b", text, re.I):
        return None
    found = set()
    for m in re.finditer(rf"(?<![\w])([{letters}])[.:：]\s+", text):
        exact = _matches((text[m.end():].splitlines() or [""])[0], options)
        if exact and m[1] not in exact:
            return None
        found.add(m[1])
    found |= {m.upper() for m in re.findall(rf"(?i:\b(?:option|choice))\s+([{letters}])\b", text)}
    found |= {a or b for a, b in re.findall(rf"\(([{letters}])\)|\[([{letters}])\]", text)}
    found |= set(re.findall(rf"(?i:\b(?:answer\s+is|should\s+be|choose))\s+([{letters}])(?=[.。!\s]*$)", text))
    return found.pop() if len(found) == 1 else None


def omnibench(text, options):
    clean = text.replace("**", "").replace("__", "").strip()
    answer, letters = _final_section(clean, options), "".join(options)
    if answer:
        return answer
    direct = re.fullmatch(rf"([{letters}])[.:：)]\s+(.+)", clean, re.S)
    if direct and _normalize(direct[2]) == _normalize(options[direct[1]]):
        return direct[1]
    parts = re.split(r"\n[ \t]*\n", clean)
    if len(parts) > 1 and re.match(rf"^[{letters}][.:：)]\s+", parts[-1]) and re.search(
            r"(?i)\b(?:answer|choice|option|order|result|conclusion)\b[^\n]*:\s*$", parts[-2]):
        answer = _final_section("Answer:\n" + parts[-1], options)
        if answer:
            return answer
    quoted = re.search(r'\bis\s+["“]([^"”]+)["”][.!?。]*$', clean, re.I)
    if "\n" not in clean and quoted and not re.search(r"\b(?:not|neither|isn.t)\b", clean[:quoted.start()], re.I):
        exact = _matches(quoted[1], options)
        if len(exact) == 1:
            return exact[0]
    return ""


def free_text(text, options):
    return ""
