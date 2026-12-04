"""Make graded training data by injecting errors into correct Swedish sentences.

The assignment's example texts are minimal pairs: a correct text, and a copy with one to three
errors added. Their scores fall with every error: about 0.95, 0.39, 0.23 and 0.09 for zero to
three errors. This module makes more text like that from correct DaLAJ and ScaLA sentences.

Most injected errors are real learner errors moved into new sentences. DaLAJ pairs every learner
mistake with its correction ("ett" -> "en", "," -> "", "på" -> "i"), so replacing the correction
with the mistake in another correct sentence recreates that error there. Three rules add common
errors that the learner pairs cover too narrowly or not at all. The first two generalise the
agreement, definiteness and pronoun errors that dominate the assignment's examples:

    word form        "ett stort hus"        -> "ett stor hus"            morphology
                     "den stora bilen"      -> "den stora bil"
    closed class     "mitt nya hus"         -> "min nya hus"             morphology
                     "Vi två borde prata."  -> "Oss två borde prata."
    verb second      "Igår åkte jag hem."   -> "Igår jag åkte hem."      syntax
    negation         "Jag kan inte komma."  -> "Jag inte kan komma."     syntax
    compound split   "en sjuksköterska"     -> "en sjuk sköterska"       spelling

and two make text that breaks none of those rules but is still poor, typed "other":

    nonsense word    a content word replaced by an unrelated one
    word salad       all words in random order (score 0.0)
"""

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

# Mean score of the assignment's 478 starter examples with 0, 1, 2 and 3 errors.
SCORE_BY_ERRORS = (0.95, 0.39, 0.23, 0.09)
SALAD_SCORE = 0.0
OTHER = "other"

ERROR_COUNTS = {1: 0.55, 2: 0.30, 3: 0.15}  # more multi-error texts than the starter set, to learn compounding
SALAD_RATE = 0.03
OPERATION_WEIGHTS = {"learner_edit": 0.45, "word_form": 0.15, "closed_class": 0.12, "verb_second": 0.07,
                     "negation": 0.07, "compound_split": 0.07, "nonsense_word": 0.07}
# The assignment's examples contain no punctuation errors, and learners' missing commas are by far
# the most frequent DaLAJ pair; scale them down so they do not dominate the injected errors.
TYPE_WEIGHTS = {"punctuation": 0.3}

FRONTED = {"Igår", "Idag", "Imorgon", "Sedan", "Sen", "Då", "Nu", "Därför", "Ibland", "Här", "Där",
           "Dessutom", "Snart", "Tyvärr", "Ofta", "Senare", "Tidigare", "Plötsligt", "Fortfarande"}
SUBORDINATORS = {"När", "Om", "Eftersom", "Medan", "Innan", "Efter", "Trots", "Fast", "Även"}
SUBJECTS = {"jag", "du", "han", "hon", "vi", "ni", "de", "den", "det", "man"}
NEGATIONS = {"inte", "aldrig"}
CLAUSE_OPENERS = {"att", "eftersom", "om", "när", "som", "medan", "innan", "fast", "därför", "så"}
# Inflectional endings that alternate within one word: swapping one for the other gives a real
# but wrong form of the same word. Adjectives stor/stort/stora, verbs flytta/flyttar and
# lägga/lägger, participles inlämnad/inlämnat. Left out because the result is often still
# grammatical: tense ("älskar" -> "älskade") and -en/-et ("språket" -> "språken").
ENDING_SWAPS = {("", "t"), ("", "a"), ("t", "a"), ("a", "ar"), ("a", "er"), ("d", "t")}
# Definite and indefinite nouns (bil/bilen, hus/huset) are both fine in many places ("ta bussen",
# "ta buss"), so they are only swapped where the change is always wrong; see word_form.
DEFINITE_SWAPS = {("", "en"), ("", "et"), ("", "n")}
ENDING_SWAPS |= {(b, a) for a, b in ENDING_SWAPS | DEFINITE_SWAPS} | DEFINITE_SWAPS
ENDING_SWAPS = sorted(ENDING_SWAPS)  # a fixed order: set order changes between runs (string hashing)
ARTICLES = {"en", "ett"}
DEFINITE_DETERMINERS = {"den", "det", "de"}
# Closed-class words whose forms differ in gender, number or case: any other form of the group is wrong.
CLOSED_CLASS = [("en", "ett"), ("den", "det", "de"), ("min", "mitt", "mina"), ("din", "ditt", "dina"),
                ("sin", "sitt", "sina"), ("denna", "detta", "dessa"), ("ingen", "inget", "inga"),
                ("någon", "något", "några"), ("vilken", "vilket", "vilka"), ("annan", "annat", "andra"),
                ("vi", "oss"), ("de", "dem"), ("jag", "mig"), ("han", "honom"), ("hon", "henne"),
                ("du", "dig"), ("mer", "fler"), ("många", "mycket")]
CLOSED_FORMS = defaultdict(set)
for group in CLOSED_CLASS:
    for form in group:
        CLOSED_FORMS[form].update(f for f in group if f != form)
TOKEN = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class LearnerEdit:
    """A learner mistake and its correction: replacing `correction` by `mistake` makes the error."""
    correction: str
    mistake: str
    types: tuple[str, ...]
    count: int

    def pattern(self) -> re.Pattern:
        # Whole words only. Punctuation only inside the sentence, before a space: "3,5" is never
        # touched, and the final full stop is never removed (that would be an easy shortcut to learn).
        if self.correction[0].isalnum():
            return re.compile(rf"(?<!\w){re.escape(self.correction)}(?!\w)")
        return re.compile(rf"{re.escape(self.correction)}(?=\s)")


def mine_edits(pairs, min_count: int = 3, min_count_lexical: int = 10, max_tokens: int = 3) -> list[LearnerEdit]:
    """Keep the (correction, mistake, types) pairs seen at least `min_count` times.

    Lexical pairs need more evidence (`min_count_lexical`): a word choice that was wrong in one
    learner's sentence is often fine in another ("människor" -> "personer"), and frequent pairs
    are mostly prepositions, which are wrong far more consistently ("i Stockholm" -> "på Stockholm").
    Insertions (empty correction) have no position to apply to, and reorderings (mistake equal to
    the correction) are not replacements, so both are left to the rules instead.
    """
    counts, types = Counter(), defaultdict(Counter)
    for correction, mistake, error_types in pairs:
        correction, mistake = (correction or "").strip(), (mistake or "").strip()
        if not correction or correction == mistake or not error_types:
            continue
        if len(correction.split()) > max_tokens or len(mistake.split()) > max_tokens:
            continue
        counts[correction, mistake] += 1
        types[correction, mistake][tuple(error_types)] += 1
    edits = [LearnerEdit(c, m, types[c, m].most_common(1)[0][0], n) for (c, m), n in sorted(counts.items())]
    return [e for e in edits if e.count >= (min_count_lexical if "lexical" in e.types else min_count)]


def tidy(text: str) -> str:
    """Collapse the spaces a replacement or deletion leaves behind."""
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([,.!?:;])", r"\1", text)


def split_punct(token: str) -> tuple[str, str]:
    """'staten,' -> ('staten', ',')"""
    match = re.match(r"^(\w+)(\W*)$", token)
    return (match.group(1), match.group(2)) if match else ("", token)


def build_vocabulary(sentences, min_count: int = 5, skip_most_frequent: int = 100) -> set[str]:
    """Lowercase words seen at least `min_count` times, minus the most frequent (function) words."""
    counts = Counter(w for s in sentences for w in re.findall(r"\w+", s) if w.isalpha() and w.islower())
    frequent = {w for w, _ in counts.most_common(skip_most_frequent)}
    return {w for w, n in counts.items() if n >= min_count and len(w) >= 3 and w not in frequent}


class Corruptor:
    """Adds one to three errors to a correct sentence; see the module docstring."""

    def __init__(self, edits: list[LearnerEdit], vocabulary: set[str], seed: int = 42):
        self.rng = random.Random(seed)
        self.vocabulary = vocabulary
        self.long_words = sorted(w for w in vocabulary if len(w) >= 6)
        self.edits_by_token = defaultdict(list)  # first token of the correction -> edits
        for edit in edits:
            self.edits_by_token[TOKEN.findall(edit.correction)[0]].append(edit)
        self.patterns = {edit: edit.pattern() for edit in edits}
        self.operations = {"learner_edit": self.learner_edit, "word_form": self.word_form,
                           "closed_class": self.closed_class, "verb_second": self.verb_second,
                           "negation": self.negation, "compound_split": self.compound_split,
                           "nonsense_word": self.nonsense_word}

    # Each operation returns (new text, error types), or None when it does not apply to the text.

    def learner_edit(self, text: str):
        candidates = [e for token in dict.fromkeys(TOKEN.findall(text)) for e in self.edits_by_token.get(token, [])
                      if self.patterns[e].search(text)]
        if not candidates:
            return None
        # Square-root weighting: frequent mistakes come up more, without "," -> "" crowding out the rest.
        weights = [e.count ** 0.5 * TYPE_WEIGHTS.get(e.types[0], 1.0) for e in candidates]
        edit = self.rng.choices(candidates, weights=weights)[0]
        match = self.rng.choice(list(self.patterns[edit].finditer(text)))
        return tidy(text[:match.start()] + edit.mistake + text[match.end():]), edit.types

    def word_form(self, text: str):
        """Give a content word another inflectional ending of the same word (stort -> stor, bilen -> bil).

        Both forms must be in the vocabulary, which leaves out the most frequent function words,
        so "som" never becomes "somna". Nouns change definiteness only after "en"/"ett"
        ("en bil" -> "en bilen") or after "den/det/de" and an adjective ("den stora bilen" ->
        "den stora bil").
        """
        tokens = text.split(" ")
        options = []
        for i, token in enumerate(tokens[1:], start=1):  # the first word is capitalised; leave it
            word, punct = split_punct(token)
            if word not in self.vocabulary:
                continue
            for ending, other in ENDING_SWAPS:
                stem = word[:len(word) - len(ending)]
                if not (word.endswith(ending) and len(stem) >= 3 and stem + other in self.vocabulary):
                    continue
                if (ending, other) in DEFINITE_SWAPS and tokens[i - 1] not in ARTICLES:
                    continue  # indefinite -> definite
                if (other, ending) in DEFINITE_SWAPS and not (i >= 2 and tokens[i - 2].lower() in DEFINITE_DETERMINERS):
                    continue  # definite -> indefinite
                options.append((i, stem + other + punct))
        if not options:
            return None
        i, replacement = self.rng.choice(options)
        tokens[i] = replacement
        return " ".join(tokens), ("morphology",)

    def closed_class(self, text: str):
        """Swap a pronoun, article or determiner for another form of it (mitt -> min, vi -> oss)."""
        tokens = text.split(" ")
        options = []
        for i, token in enumerate(tokens):
            word, punct = split_punct(token)
            capitalised = i == 0 and word[:1].isupper()
            key = word.lower() if capitalised else word
            options += [(i, (form.capitalize() if capitalised else form) + punct)
                        for form in sorted(CLOSED_FORMS.get(key, ()))]
        if not options:
            return None
        i, replacement = self.rng.choice(options)
        tokens[i] = replacement
        return " ".join(tokens), ("morphology",)

    def verb_second(self, text: str):
        """Put the subject before the verb after a fronted adverbial or subordinate clause."""
        tokens = text.split(" ")
        slots = [i for i in range(1, len(tokens) - 1)
                 if tokens[i].isalpha() and tokens[i].islower() and tokens[i] not in SUBJECTS
                 and tokens[i + 1] in SUBJECTS
                 and ((i == 1 and tokens[0] in FRONTED)
                      or (i >= 3 and tokens[i - 1].endswith(",") and tokens[0] in SUBORDINATORS))]
        if not slots:
            return None
        i = self.rng.choice(slots)
        tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
        return " ".join(tokens), ("syntax",)

    def negation(self, text: str):
        """Put 'inte'/'aldrig' on the wrong side of the verb, in the two patterns where that is always wrong.

        Main clause, sentence-initial subject:  "Jag kan inte komma."   -> "Jag inte kan komma."
        Subordinate clause:                     "att jag inte kan komma" -> "att jag kan inte komma"
        Other positions are left alone: "Om inte människor förstår" is still grammatical.
        """
        tokens = text.split(" ")
        swaps = []
        if len(tokens) > 3 and tokens[0].lower() in SUBJECTS and tokens[1].isalpha() and tokens[1].islower() \
                and tokens[1] not in SUBJECTS and tokens[2] in NEGATIONS:
            swaps.append(1)
        swaps += [i for i in range(2, len(tokens) - 1)
                  if tokens[i - 2].lower() in CLAUSE_OPENERS and tokens[i - 1] in SUBJECTS
                  and tokens[i] in NEGATIONS and tokens[i + 1].isalpha() and tokens[i + 1].islower()]
        if not swaps:
            return None
        i = self.rng.choice(swaps)
        tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
        return " ".join(tokens), ("syntax",)

    def compound_split(self, text: str):
        """Write a compound as two words when both halves are words of their own."""
        tokens = text.split(" ")
        options = []
        for i, token in enumerate(tokens):
            word, punct = split_punct(token)
            if len(word) >= 10 and word.isalpha() and word.islower():
                options += [(i, word[:j], word[j:], punct) for j in range(4, len(word) - 3)
                            if word[:j] in self.vocabulary and word[j:] in self.vocabulary]
        if not options:
            return None
        i, left, right, punct = self.rng.choice(options)
        tokens[i] = f"{left} {right}{punct}"
        return " ".join(tokens), ("spelling",)

    def nonsense_word(self, text: str):
        """Replace a content word by an unrelated word, so the sentence stops making sense."""
        tokens = text.split(" ")
        slots = [i for i in range(1, len(tokens))
                 if len(split_punct(tokens[i])[0]) >= 6 and split_punct(tokens[i])[0].islower()]
        if not slots or not self.long_words:
            return None
        i = self.rng.choice(slots)
        word, punct = split_punct(tokens[i])
        replacement = self.rng.choice(self.long_words)
        if replacement == word:
            return None
        tokens[i] = replacement + punct
        return " ".join(tokens), (OTHER,)

    def word_salad(self, text: str):
        words = text.split(" ")
        shuffled = words[:]
        self.rng.shuffle(shuffled)
        return (" ".join(shuffled), (OTHER,)) if shuffled != words else None

    def corrupt(self, text: str):
        """Return (corrupted text, error types, score), or None if no error could be added."""
        if self.rng.random() < SALAD_RATE and (salad := self.word_salad(text)):
            return salad[0], [OTHER], SALAD_SCORE
        wanted = self.rng.choices(list(ERROR_COUNTS), weights=list(ERROR_COUNTS.values()))[0]
        names, weights = list(OPERATION_WEIGHTS), list(OPERATION_WEIGHTS.values())
        applied, types, seen = 0, set(), {text}
        for _ in range(wanted * 6):  # some operations do not apply to every sentence; try others
            if applied == wanted:
                break
            result = self.operations[self.rng.choices(names, weights=weights)[0]](text)
            if result and result[0] not in seen:  # "seen": a later swap may not undo an earlier one
                text, new_types = result
                seen.add(text)
                applied += 1
                types.update(new_types)
        if not applied:
            return None
        return text, sorted(types), SCORE_BY_ERRORS[min(applied, 3)]
