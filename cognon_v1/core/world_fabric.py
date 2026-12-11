"""Curated connected world fabric — not a WordNet dump.

Dense MEANS / IS_A / CAUSES / REQUIRES / ENABLES / USED_FOR structure so
asks like life, electricity, philosophy, critical thinking fire real fabric.
Also maps topics to public source URLs for gap auto-research.
"""

from __future__ import annotations

# (subject, relation, object) — object is concept for structural rels, text for MEANS/HAS_PROPERTY-like
FABRIC: list[tuple[str, str, str]] = [
    # —— mind / knowing ——
    ("consciousness", "MEANS", "the state of being aware of experience"),
    ("consciousness", "IS_A", "process"),
    ("consciousness", "LOCATED_IN", "mind"),
    ("attention", "MEANS", "selective focusing of awareness"),
    ("attention", "PART_OF", "mind"),
    ("memory", "MEANS", "retained traces of experience that can guide action"),
    ("memory", "ENABLES", "learning"),
    ("belief", "MEANS", "a held claim about what is the case"),
    ("belief", "CAN", "be revised by evidence"),
    ("truth", "MEANS", "correspondence between a claim and what is the case"),
    ("truth", "USED_FOR", "evaluating beliefs"),
    ("evidence", "MEANS", "observations or reasons that support or weaken a claim"),
    ("evidence", "ENABLES", "belief"),
    ("reason", "MEANS", "the capacity to form and evaluate arguments"),
    ("reason", "USED_FOR", "critical thinking"),
    ("understanding", "MEANS", "grasping how parts relate so prediction becomes possible"),
    ("understanding", "REQUIRES", "knowledge"),
    ("intelligence", "MEANS", "the capacity to acquire and use structure to solve novel problems"),
    ("intelligence", "ENABLES", "prediction"),
    ("genesis", "HAS_PROPERTY", "local"),
    ("genesis", "USED_FOR", "learning from experience"),
    ("you", "IS_A", "human"),
    ("you", "IS_A", "founder"),
    ("ezana", "IS_A", "human"),
    ("ezana", "IS_A", "founder"),
    ("founder", "IS_A", "human"),
    ("founder", "CAN", "teach"),

    # —— critical thinking ——
    ("critical thinking", "MEANS", "examining claims by testing evidence, assumptions, and alternatives"),
    ("critical thinking", "IS_A", "process"),
    ("critical thinking", "REQUIRES", "evidence"),
    ("critical thinking", "REQUIRES", "reason"),
    ("critical thinking", "USED_FOR", "reducing error"),
    ("argument", "MEANS", "a set of premises offered to support a conclusion"),
    ("argument", "USED_FOR", "critical thinking"),
    ("premise", "MEANS", "a claim assumed in an argument"),
    ("conclusion", "MEANS", "the claim an argument tries to establish"),
    ("fallacy", "MEANS", "a pattern of reasoning that looks supportive but fails"),
    ("fallacy", "DIFFERENT_FROM", "valid argument"),
    ("assumption", "MEANS", "an unstated claim taken as given"),
    ("assumption", "CAN", "be questioned"),
    ("hypothesis", "MEANS", "a provisional explanation open to test"),
    ("hypothesis", "REQUIRES", "evidence"),
    ("theory", "MEANS", "a coherent explanatory structure supported by evidence"),
    ("theory", "IS_A", "model"),
    ("model", "MEANS", "a simplified structure used to predict or explain"),
    ("model", "USED_FOR", "prediction"),
    ("induction", "MEANS", "generalizing from particular observations"),
    ("deduction", "MEANS", "deriving conclusions that must follow if premises are true"),
    ("abduction", "MEANS", "inferring the best provisional explanation of observations"),
    ("falsification", "MEANS", "showing a claim fails against a distinguishing observation"),
    ("falsification", "USED_FOR", "critical thinking"),
    ("bias", "MEANS", "a systematic tilt that distorts judgment"),
    ("bias", "CAUSES", "error"),
    ("skepticism", "MEANS", "withholding full assent until evidence is adequate"),
    ("skepticism", "USED_FOR", "critical thinking"),

    # —— philosophy ——
    ("philosophy", "MEANS", "systematic inquiry into existence, knowledge, value, and mind"),
    ("philosophy", "IS_A", "inquiry"),
    ("philosophy", "USED_FOR", "clarifying fundamental questions"),
    ("inquiry", "MEANS", "structured seeking that follows questions with reasons"),
    ("epistemology", "MEANS", "the study of knowledge, justification, and belief"),
    ("epistemology", "PART_OF", "philosophy"),
    ("epistemology", "USED_FOR", "understanding knowledge"),
    ("ontology", "MEANS", "the study of what kinds of things exist"),
    ("ontology", "PART_OF", "philosophy"),
    ("ethics", "MEANS", "the study of right action and good lives"),
    ("ethics", "PART_OF", "philosophy"),
    ("metaphysics", "MEANS", "inquiry into the basic structure of reality"),
    ("metaphysics", "PART_OF", "philosophy"),
    ("logic", "MEANS", "the study of valid inference"),
    ("logic", "PART_OF", "philosophy"),
    ("logic", "USED_FOR", "argument"),
    ("phenomenology", "MEANS", "the study of experience as it appears"),
    ("phenomenology", "PART_OF", "philosophy"),
    ("free will", "MEANS", "the capacity to choose among alternatives in a way that agents own"),
    ("free will", "LOCATED_IN", "human"),
    ("meaning", "MEANS", "the significance a symbol or life can carry"),
    ("value", "MEANS", "what is worth seeking or protecting"),
    ("agency", "MEANS", "the capacity to act for reasons"),
    ("agency", "REQUIRES", "mind"),

    # —— science method ——
    ("science", "MEANS", "public methods for building reliable models of the world through test"),
    ("science", "IS_A", "inquiry"),
    ("science", "REQUIRES", "evidence"),
    ("science", "USED_FOR", "prediction"),
    ("experiment", "MEANS", "an intervention designed to distinguish hypotheses"),
    ("experiment", "USED_FOR", "science"),
    ("observation", "MEANS", "a recorded encounter with the world"),
    ("observation", "CAUSES", "evidence"),
    ("measurement", "MEANS", "assigning quantity to an observation under a standard"),
    ("measurement", "USED_FOR", "science"),
    ("causation", "MEANS", "a relation in which one event makes another more likely or necessary"),
    ("causation", "USED_FOR", "explanation"),
    ("explanation", "MEANS", "showing how a fact follows from a structure or cause"),
    ("explanation", "REQUIRES", "model"),
    ("research", "MEANS", "systematic investigation that gathers and weighs sources"),
    ("research", "USED_FOR", "closing gaps"),
    ("paper", "MEANS", "a written research report with claims, methods, and evidence"),
    ("paper", "USED_FOR", "research"),
    ("peer review", "MEANS", "critical evaluation of a paper by independent experts"),
    ("peer review", "USED_FOR", "science"),

    # —— physics / electricity ——
    ("electricity", "MEANS", "the flow and interaction of electric charge that can do work"),
    ("electricity", "IS_A", "phenomenon"),
    ("electricity", "CAUSES", "current"),
    ("electricity", "USED_FOR", "powering machines"),
    ("electricity", "REQUIRES", "charge"),
    ("charge", "MEANS", "a fundamental property of matter that produces electromagnetic force"),
    ("current", "MEANS", "the rate of flow of electric charge"),
    ("voltage", "MEANS", "electric potential difference that drives current"),
    ("voltage", "CAUSES", "current"),
    ("resistance", "MEANS", "opposition to electric current in a material"),
    ("circuit", "MEANS", "a closed path that allows electric current"),
    ("circuit", "REQUIRES", "electricity"),
    ("magnetism", "MEANS", "forces arising from moving charges and magnetic materials"),
    ("electromagnetism", "MEANS", "the unified interaction of electricity and magnetism"),
    ("electromagnetism", "IS_A", "force"),
    ("energy", "MEANS", "the capacity to cause change or do work"),
    ("energy", "ENABLES", "life"),
    ("energy", "ENABLES", "electricity"),
    ("matter", "MEANS", "what occupies space and has mass"),
    ("matter", "HAS_PROPERTY", "mass"),
    ("force", "MEANS", "an influence that can change the motion of matter"),
    ("force", "CAUSES", "acceleration"),
    ("gravity", "MEANS", "the attraction between masses"),
    ("gravity", "IS_A", "force"),
    ("light", "MEANS", "electromagnetic radiation visible to humans"),
    ("light", "IS_A", "energy"),
    ("heat", "MEANS", "energy transfer associated with temperature difference"),
    ("heat", "IS_A", "energy"),
    ("atom", "MEANS", "the basic unit of a chemical element"),
    ("atom", "PART_OF", "matter"),
    ("electron", "MEANS", "a negatively charged particle that can move as current"),
    ("electron", "PART_OF", "atom"),
    ("electron", "HAS_PROPERTY", "charge"),
    ("proton", "MEANS", "a positively charged particle in the atomic nucleus"),
    ("proton", "PART_OF", "atom"),
    ("physics", "MEANS", "the science of matter, energy, space, and their interactions"),
    ("physics", "PART_OF", "science"),
    ("physics", "USED_FOR", "explaining electricity"),

    # —— biology ——
    ("biology", "MEANS", "the science of living systems"),
    ("biology", "PART_OF", "science"),
    ("cell", "MEANS", "the basic structural unit of organisms"),
    ("cell", "PART_OF", "organism"),
    ("cell", "REQUIRES", "energy"),
    ("dna", "MEANS", "the molecule that stores genetic instructions"),
    ("dna", "LOCATED_IN", "cell"),
    ("evolution", "MEANS", "change in heritable traits of populations across generations"),
    ("evolution", "CAUSES", "adaptation"),
    ("adaptation", "MEANS", "a trait that improves fitness in an environment"),
    ("brain", "MEANS", "the organ that coordinates sensing, learning, and action in animals"),
    ("brain", "PART_OF", "human"),
    ("brain", "ENABLES", "mind"),
    ("neuron", "MEANS", "a cell that transmits electrical and chemical signals"),
    ("neuron", "PART_OF", "brain"),
    ("ecosystem", "MEANS", "interacting organisms and their physical environment"),
    ("ecosystem", "REQUIRES", "energy"),

    # —— language / math / computation ——
    ("language", "MEANS", "a shared system of symbols for expressing structure and meaning"),
    ("language", "ENABLES", "communication"),
    ("communication", "MEANS", "transfer of structure between minds"),
    ("communication", "REQUIRES", "language"),
    ("symbol", "MEANS", "a token that stands for something else by convention or mapping"),
    ("symbol", "USED_FOR", "language"),
    ("number", "MEANS", "an abstract measure of quantity"),
    ("number", "PART_OF", "math"),
    ("proof", "MEANS", "a deduction that establishes a mathematical claim"),
    ("proof", "USED_FOR", "math"),
    ("algorithm", "MEANS", "a finite procedure that transforms inputs into outputs"),
    ("algorithm", "USED_FOR", "computation"),
    ("computation", "MEANS", "mechanical transformation of symbols by rules"),
    ("computation", "ENABLES", "ai"),
    ("information", "MEANS", "differences that make a difference for a receiver"),
    ("information", "USED_FOR", "communication"),

    # —— society / action ——
    ("society", "MEANS", "a coordinated group of humans with shared institutions"),
    ("society", "REQUIRES", "communication"),
    ("technology", "MEANS", "tools and methods that extend human capability"),
    ("technology", "ENABLES", "science"),
    ("tool", "MEANS", "an artifact used to achieve a purpose"),
    ("tool", "USED_FOR", "action"),
    ("action", "MEANS", "behavior directed toward an end"),
    ("action", "REQUIRES", "agency"),
    ("goal", "MEANS", "a state an agent seeks to bring about"),
    ("goal", "ENABLES", "action"),
    ("planning", "MEANS", "organizing steps toward a goal under constraints"),
    ("planning", "REQUIRES", "prediction"),

    # —— filler words should not become knowledge claims, but resolve politely ——
    ("thanks", "MEANS", "an expression of gratitude, not a concept to model"),
    ("have", "MEANS", "to possess or experience; often a grammatical helper"),
]

# Public pages the mind may read when a gap has no local fabric yet.
# Prefer Stanford Encyclopedia / Wikipedia plain pages (HTML).
SOURCE_URLS: dict[str, str] = {
    "electricity": "https://en.wikipedia.org/wiki/Electricity",
    "philosophy": "https://en.wikipedia.org/wiki/Philosophy",
    "epistemology": "https://plato.stanford.edu/entries/epistemology/",
    "critical thinking": "https://en.wikipedia.org/wiki/Critical_thinking",
    "consciousness": "https://plato.stanford.edu/entries/consciousness/",
    "causation": "https://plato.stanford.edu/entries/causation-metaphysics/",
    "logic": "https://en.wikipedia.org/wiki/Logic",
    "evolution": "https://en.wikipedia.org/wiki/Evolution",
    "electromagnetism": "https://en.wikipedia.org/wiki/Electromagnetism",
    "falsification": "https://en.wikipedia.org/wiki/Falsifiability",
    "phenomenology": "https://plato.stanford.edu/entries/phenomenology/",
    "free will": "https://plato.stanford.edu/entries/freewill/",
    "information": "https://en.wikipedia.org/wiki/Information",
    "algorithm": "https://en.wikipedia.org/wiki/Algorithm",
}


def fabric_for(label: str) -> list[tuple[str, str, str]]:
    key = (label or "").strip().casefold()
    if not key:
        return []
    hits = [t for t in FABRIC if t[0].casefold() == key or t[2].casefold() == key]
    # Prefer subject matches first
    subj = [t for t in hits if t[0].casefold() == key]
    return subj or hits


def source_url_for(label: str) -> str | None:
    key = (label or "").strip().casefold()
    return SOURCE_URLS.get(key)
