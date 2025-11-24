"""grammar_features.py
Extracts features from text to serve as input to the regression model.
Features included:
- length (num words)
- avg word length
- sentence count
- LanguageTool grammar error count
- POS tag distributions (proportions)
- basic readability metrics
"""
import language_tool_python
import spacy
import numpy as np

# load spacy model lazily
_nlp = None

def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load('en_core_web_sm')
    return _nlp

_tool = language_tool_python.LanguageTool('en-US')

def extract_features_from_text(text):
    nlp = _get_nlp()
    doc = nlp(text)
    words = [t.text for t in doc if not t.is_space]
    num_words = len(words)
    sentences = list(doc.sents)
    num_sentences = max(1, len(sentences))
    avg_word_len = np.mean([len(w) for w in words]) if words else 0.0

    # LanguageTool matches
    matches = _tool.check(text)
    grammar_errors = len(matches)

    # POS distribution (nouns, verbs, adjectives, adverbs, pronouns, others)
    pos_counts = {'NOUN':0,'VERB':0,'ADJ':0,'ADV':0,'PRON':0,'OTHER':0}
    for tok in doc:
        if tok.pos_ in pos_counts:
            pos_counts[tok.pos_] += 1
        else:
            pos_counts['OTHER'] += 1

    # proportions
    pos_props = [pos_counts['NOUN']/max(1,num_words),
                 pos_counts['VERB']/max(1,num_words),
                 pos_counts['ADJ']/max(1,num_words),
                 pos_counts['ADV']/max(1,num_words),
                 pos_counts['PRON']/max(1,num_words),
                 pos_counts['OTHER']/max(1,num_words)]

    # basic features
    features = {
        'num_words': num_words,
        'avg_word_len': avg_word_len,
        'num_sentences': num_sentences,
        'grammar_errors': grammar_errors,
    }
    # extend with pos props
    for i, k in enumerate(['prop_noun','prop_verb','prop_adj','prop_adv','prop_pron','prop_other']):
        features[k] = pos_props[i]

    # return as list ordered for model consistency
    keys = ['num_words','avg_word_len','num_sentences','grammar_errors',
            'prop_noun','prop_verb','prop_adj','prop_adv','prop_pron','prop_other']
    return [features[k] for k in keys], keys