"""Model-input layout shared by pretraining and the downstream caches (same as the MIMIC pipeline
tokenizer in 'mimiciv' mode with add_cls):

  encoder : [CLS] [gender] body... [EOS]   (CLS prepended after masking; never masked)
  decoder : [gender] body... [EOS]         (no CLS; GPT-2 / LLaMA3)
  visit_date = 365 * age_in_years(event day) + day_of_year(event day), clamped to [0, 43799]
  domain     = common.DOMAIN_ID (0 for CLS / gender / EOS)
Downstream truncation keeps the gender token + the most recent body tokens so that the row is
<= max_len (cut first, merge second — merges never cross a cut — truncate last).
Pretraining keeps the FIRST max_len tokens from the crop start (as the MIMIC pipeline pretraining).
"""
import numpy as np

from .common import SPECIAL_TOKENS

PAD, CLS, MASK, EOS, UNK = (SPECIAL_TOKENS.index(t) for t in ('PAD', 'CLS', 'MASK', 'EOS', 'UNK'))
VD_MAX = 43799


def visit_date(day, birth_day):
    day = np.asarray(day, dtype=np.int64)
    d = day.astype('datetime64[D]')
    doy = (d - d.astype('datetime64[Y]').astype('datetime64[D]')).astype(np.int64)
    age = np.floor((day - int(birth_day)) / 365.25).astype(np.int64)
    return np.clip(365 * age + doy, 0, VD_MAX)


def recent_body(tok, day, dom, max_len, cls=True):
    """Keep the most recent tokens so that [CLS] + gender + body + [EOS] <= max_len."""
    room = max_len - (3 if cls else 2)
    if len(tok) > room:
        tok, day, dom = tok[-room:], day[-room:], dom[-room:]
    return tok, day, dom


def assemble(gender_tok, tok, day, dom, birth_day, max_len, cls=True):
    """-> ids, vdate, dom (unpadded int64 arrays) for [CLS?] gender body EOS, truncated from the END
    (callers that need recent tokens trim the body first with recent_body)."""
    vd_body = visit_date(day, birth_day) if len(day) else np.zeros(0, np.int64)
    first = vd_body[0] if len(vd_body) else 0
    last = vd_body[-1] if len(vd_body) else first
    ids = np.r_[[gender_tok], tok, [EOS]].astype(np.int64)
    vd = np.r_[[first], vd_body, [last]].astype(np.int64)
    dm = np.r_[[0], dom, [0]].astype(np.int64)
    if cls:
        ids, vd, dm = np.r_[[CLS], ids], np.r_[[first], vd], np.r_[[0], dm]
    return ids[:max_len], vd[:max_len], dm[:max_len]


def mlm_mask(ids, vocab_size, rng, mask_prob=0.15, skip_first=True):
    """BERT masking as Tokenizer.random_mask: 15% of positions; 80% MASK, 10% random id (uniform over
    the whole vocabulary, specials included), 10% unchanged. labels = -1 where not selected.
    skip_first: position 0 is CLS (never masked; MIMIC prepends CLS after masking)."""
    ids = ids.copy()
    labels = np.full(len(ids), -1, np.int64)
    r = rng.random(len(ids))
    if skip_first:
        r[0] = 1.0
    sel = r < mask_prob
    labels[sel] = ids[sel]
    u = r[sel] / mask_prob
    rep = ids[sel]
    rep = np.where(u < 0.8, MASK, np.where(u < 0.9, rng.integers(0, vocab_size, len(rep)), rep))
    ids[sel] = rep
    return ids, labels
