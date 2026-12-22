"""Small, auditable pair features: no external lexicons or business lookup."""
from collections import Counter
from functools import lru_cache
import math
import unicodedata
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

FEATURE_NAMES = [
    'name_ratio', 'name_token_sort', 'name_token_set', 'name_partial', 'name_jw', 'name_edit',
    'address_ratio', 'address_token_sort', 'address_token_set', 'address_partial', 'address_jw', 'address_edit',
    'name_exact', 'address_exact', 'address_missing',
    'name_jaccard', 'name_containment', 'address_jaccard', 'address_containment',
    'number_jaccard', 'number_containment', 'number_conflict', 'number_missing',
    'name_len_ratio', 'address_len_ratio', 'name_tokens_ratio', 'address_tokens_ratio',
    'rare_name_weight', 'rare_address_weight', 'rare_name_hits', 'rare_address_hits',
    'retrieval_score', 'source3', 'name_ascii_fold_ratio', 'address_ascii_fold_ratio',
    'name_nonlatin_q', 'name_nonlatin_t', 'address_nonlatin_q', 'address_nonlatin_t',
    'name_acronym_equal', 'name_multiset_overlap', 'address_multiset_overlap',
]


@lru_cache(maxsize=40000)
def describe(text):
    words = text.split()
    word_set = set(words)
    numbers = {w for w in word_set if any(ch.isdigit() for ch in w)}
    # Strip combining accents only from Latin letters, preserving marks in other scripts.
    folded = []
    last_latin = False
    for ch in unicodedata.normalize('NFD', text):
        if unicodedata.category(ch).startswith('M'):
            if not last_latin:
                folded.append(ch)
        else:
            last_latin = 'LATIN' in unicodedata.name(ch, '')
            folded.append(ch)
    nonlatin = any(ch.isalpha() and 'LATIN' not in unicodedata.name(ch, '') for ch in text)
    return words, word_set, numbers, ''.join(folded), nonlatin, ''.join(w[0] for w in words)


def overlap(a, b):
    if not a or not b:
        return 0.0, 0.0
    n = len(a & b)
    return n / len(a | b), n / min(len(a), len(b))


def ratio(a, b):
    return min(a, b) / max(a, b) if max(a, b) else 0.0


def text_features(a, b):
    if not a or not b:
        return [0.0] * 6
    return [fuzz.ratio(a,b)/100, fuzz.token_sort_ratio(a,b)/100,
            fuzz.token_set_ratio(a,b)/100, fuzz.partial_ratio(a,b)/100,
            JaroWinkler.normalized_similarity(a,b), Levenshtein.normalized_similarity(a,b)]


def one_pair(qname, qaddress, tname, taddress, ns, ads, nh, ah, retrieval_score, source):
    qn, tn, qa, ta = [describe(x) for x in (qname, tname, qaddress, taddress)]
    num_overlap = overlap(qa[2], ta[2])
    values = text_features(qname,tname) + text_features(qaddress,taddress)
    values += [float(qname==tname), float(bool(qaddress) and qaddress==taddress), float(not taddress)]
    values += list(overlap(qn[1],tn[1])) + list(overlap(qa[1],ta[1])) + list(num_overlap)
    values += [float(bool(qa[2] and ta[2]) and not qa[2]&ta[2]), float(not qa[2] or not ta[2])]
    values += [ratio(len(qname),len(tname)), ratio(len(qaddress),len(taddress)),
               ratio(len(qn[0]),len(tn[0])), ratio(len(qa[0]),len(ta[0]))]
    values += [ns,ads,nh,ah,retrieval_score,float(source==3),
               fuzz.ratio(qn[3],tn[3])/100, fuzz.ratio(qa[3],ta[3])/100 if taddress else 0.0]
    values += [float(qn[4]),float(tn[4]),float(qa[4]),float(ta[4]),float(len(qn[5])>1 and qn[5]==tn[5])]
    for a,b in ((qn[0],tn[0]),(qa[0],ta[0])):
        values.append(sum((Counter(a)&Counter(b)).values()) / max(len(a),len(b),1))
    return values


def batch_features(rows):
    result = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    for i, row in enumerate(rows):
        result[i] = one_pair(row['qname'],row['qaddress'],row['tname'],row['taddress'],
                             row['ns'],row['ads'],row['nh'],row['ah'],row['retrieval_score'],row['source'])
    return result
