"""Conservative, offset-preserving sentence windows for noisy corpus text."""
import re

MAX_WINDOW_SENTENCES = 7
DEFAULT_CONTEXT_SENTENCES = 3
MAX_SENTENCE_CHARACTERS = 2000
MAX_WINDOW_CHARACTERS = MAX_WINDOW_SENTENCES * MAX_SENTENCE_CHARACTERS
BOUNDARY_VERSION = 'conservative_missing_space_unicode_markup_v3_2'

# Whitespace is optional: scraped text often contains "sentence.Next sentence".
# Count ambiguous punctuation conservatively, while protecting decimal points,
# URL/email interiors, and internal dots in initialisms such as U.S.A.
BOUNDARY = re.compile(
    r'''(?P<punct>[.!?\u2026\u3002\uff01\uff1f]+)["'\u201c\u201d\u2018\u2019)\]}\u00bb\u203a\u300d\u300f\u3011]*(?P<space>\s*)'''
    r'''|(?P<newline>[\r\n\f\v\x85\u2028\u2029]+)'''
    r'''|(?P<escaped>(?:\\[nr]|\\u(?:002[eE]|0021|003[fF]|202[89]))+)'''
    r'''|(?P<html><\s*/?\s*(?:p|div|br|li|tr|h[1-6]|section|article|blockquote)\b[^>]*>)''',
    re.I)
PROTECTED = re.compile(
    r'''(?:https?://|www\.)[^\s<>"']+'''
    r'''|\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b'''
    r'''|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|mil|io|co|uk|ch|de|fr|ca|au)\b'''
    r'''|\b(?:[A-Za-z]\.){2,}''', re.I)


def validate_context_sentences(context_sentences):
    if not isinstance(context_sentences, int) or not 0 <= context_sentences <= 3:
        raise ValueError('context_sentences must be 0..3: at most 7 sentences total')


def sentence_spans(text, limit=None, *, protected_pattern=None):
    """Return exact text offsets, or None on exceeding an optional count cap."""
    spans = []
    previous = 0
    protected = []
    for match in (PROTECTED if protected_pattern is None else protected_pattern).finditer(text):
        # The final period can still end a sentence, including after a URL.
        token = match.group().rstrip('.!?\u2026\u3002\uff01\uff1f,;:\"\'\u201d\u2019)]}')
        protected.append((match.start(), match.start() + len(token)))
    protected_index = 0
    for boundary in BOUNDARY.finditer(text):
        if boundary.group('punct') is not None:
            position = boundary.start()
            while protected_index < len(protected) and protected[protected_index][1] <= position:
                protected_index += 1
            if (protected_index < len(protected) and protected[protected_index][0] <= position
                    and boundary.end('punct') <= protected[protected_index][1]):
                continue
            if (boundary.group('punct') == '.' and 0 < position < len(text) - 1
                    and text[position - 1].isdecimal() and text[position + 1].isdecimal()):
                continue
        end = boundary.start('space') if boundary.group('space') is not None else boundary.start()
        start = previous
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))
            if limit is not None and len(spans) > limit:
                return None
        previous = boundary.end()
    end = len(text)
    while previous < end and text[previous].isspace():
        previous += 1
    while end > previous and text[end - 1].isspace():
        end -= 1
    if previous < end:
        spans.append((previous, end))
    return None if limit is not None and len(spans) > limit else spans


def window_rejection(spans):
    if not 1 <= len(spans) <= MAX_WINDOW_SENTENCES:
        return 'sentence_count'
    if any(end - start > MAX_SENTENCE_CHARACTERS for start, end in spans):
        return 'oversized_sentence'
    if spans[-1][1] - spans[0][0] > MAX_WINDOW_CHARACTERS:
        return 'oversized_window'
    return None


def sentence_fields(text, spans, start, end):
    selected = [(max(start, a), min(end, b)) for a, b in spans if b > start and a < end]
    reason = window_rejection(selected)
    if reason:
        raise ValueError(f'Invalid extracted window: {reason}')
    return {'sentence_list': [text[a:b] for a, b in selected],
            'sentence_document_char_spans': [list(span) for span in selected],
            'sentence_count': len(selected)}


def window_config():
    return {'max_window_sentences': MAX_WINDOW_SENTENCES,
            'max_sentence_characters': MAX_SENTENCE_CHARACTERS,
            'max_window_characters': MAX_WINDOW_CHARACTERS,
            'sentence_boundary_version': BOUNDARY_VERSION,
            'sentence_boundary_pattern': BOUNDARY.pattern,
            'protected_token_pattern': PROTECTED.pattern,
            'oversized_window_policy': 'reject candidate without truncating text',
            'sentence_boundary_limitations': 'Conservative punctuation/newline/markup boundaries can over-segment abbreviations and wrapped prose; this is not semantic sentence validation.'}
