"""
Reliability-Aware Prompt Builder — NOVEL component of GroundDerm.

Translates grounding-verified concept predictions into structured LLM prompts
with graduated confidence levels. Each concept carries a reliability tag
(HIGH / MODERATE / INCONCLUSIVE) derived from spatial grounding verification,
enabling the LLM to weigh evidence appropriately.

Reference: Patrício et al., CSBJ 2025 (baseline prompt structure).
"""

from typing import Dict, List, Tuple, Optional


# =============================================================================
# PROMPT COMPONENTS
# =============================================================================

SYSTEM_INSTRUCTION = (
    "You are a board-certified dermatologist. "
    "Classify the skin lesion based ONLY on the dermoscopic concepts provided. "
    "Answer with exactly one letter: A or B. "
    "Do not explain."
)

SYSTEM_INSTRUCTION_COT = (
    "You are a board-certified dermatologist. "
    "Classify the skin lesion based ONLY on the dermoscopic concepts provided. "
    "First, briefly reason about what the findings suggest. "
    "Then state your final answer as: Answer: A or Answer: B"
)

CLINICAL_REFERENCE = (
    "### Dermoscopic Criteria Reference\n\n"
    "[A] NEVUS (Benign)\n"
    "- Symmetric shape, color, and structure\n"
    "- Regular pigment network thinning at edges\n"
    "- Uniform dots and globules with regular distribution\n"
    "- Homogeneous, organized patterns\n\n"
    "[B] MELANOMA (Malignant)\n"
    "- Asymmetry in shape, color, or structure\n"
    "- Atypical pigment network: thickened, irregular, or abruptly ending lines\n"
    "- Blue-whitish veil, irregular streaks, or regression structures\n"
    "- Irregular dots and globules of variable size\n"
    "- Multiple colors or heterogeneous patterns"
)

QUERY_TEMPLATE = (
    "### Case\n"
    "Dermoscopic findings:\n"
    "{concepts}\n\n"
    "Options:\n"
    "A. Nevus (Benign)\n"
    "B. Melanoma (Malignant)\n\n"
    "Answer:"
)

DEMO_TEMPLATE = (
    "Example:\n"
    "  Findings: {concepts}\n"
    "  Answer: {letter}"
)


# =============================================================================
# Confidence tags derived from grounding reliability
# =============================================================================

CONFIDENCE_TAGS = {
    "reliable":   "HIGH CONFIDENCE",
    "uncertain":  "MODERATE CONFIDENCE",
    "unreliable": "INCONCLUSIVE",
}


# =============================================================================
# BUILDER CLASS
# =============================================================================

class ReliabilityAwarePromptBuilder:
    """
    Builds LLM prompts with grounding-verified confidence levels.

    Each concept is tagged with its reliability category so the LLM can
    weigh strong evidence more heavily than uncertain observations.
    This is GroundDerm's key novelty: spatial grounding → prompt confidence.
    """

    def __init__(
        self,
        concept_descriptions: Optional[Dict[str, str]] = None,
        class_names: Optional[Dict[int, str]] = None,
        use_graduated_confidence: bool = True,
        num_few_shot: int = 4,
        prompting_strategy: str = "direct",
    ):
        self.concept_descriptions = concept_descriptions or {}
        self.class_names = class_names or {0: "Nevus", 1: "Melanoma"}
        self.use_graduated = use_graduated_confidence
        self.num_few_shot = num_few_shot
        self.prompting_strategy = prompting_strategy  # "direct", "cot", "cot-sc"

    # -----------------------------------------------------------------
    # Core: concept list with graduated confidence
    # -----------------------------------------------------------------

    def build_concept_description(
        self,
        filtered_concepts: Dict[str, Tuple[bool, str, float]],
    ) -> str:
        """Format filtered concepts with presence status and confidence tags.

        Graduated confidence mode (default):
            • [PRESENT | HIGH CONFIDENCE] Atypical pigment network — irregular,
              disrupted pigment network with broken lines and variable thickness
            • [ABSENT  | MODERATE CONFIDENCE] Blue-Whitish Veil
            • [INCONCLUSIVE] Regular Streaks

        Binary mode (ablation):
            • [PRESENT] Atypical pigment network
            • [ABSENT]  Blue-Whitish Veil
        """
        present_lines = []
        absent_lines = []
        inconclusive_lines = []

        for name, (is_present, category, r_score) in filtered_concepts.items():
            display_name = name.replace("_", " ").title()
            description = self.concept_descriptions.get(name, "")

            if self.use_graduated:
                tag = CONFIDENCE_TAGS.get(category, "INCONCLUSIVE")

                if category == "unreliable":
                    # Show inconclusive concepts separately so the LLM knows
                    # the observation was attempted but spatially unverified
                    inconclusive_lines.append(f"  • [INCONCLUSIVE] {display_name}")
                    continue

                if is_present:
                    line = f"  • [PRESENT | {tag}] {display_name}"
                    if description:
                        line += f" — {description}"
                    present_lines.append(line)
                else:
                    absent_lines.append(f"  • [ABSENT | {tag}] {display_name}")
            else:
                # Binary mode: simple present/absent, skip unreliable
                if category == "unreliable":
                    continue
                if is_present:
                    present_lines.append(f"  • [PRESENT] {display_name}")
                else:
                    absent_lines.append(f"  • [ABSENT] {display_name}")

        if not present_lines and not absent_lines and not inconclusive_lines:
            return "  No reliable dermoscopic features identified."

        # Order: present first (most diagnostic), then absent, then inconclusive
        all_lines = present_lines + absent_lines
        if inconclusive_lines:
            all_lines += inconclusive_lines

        return "\n".join(all_lines)

    # -----------------------------------------------------------------
    # Few-shot demonstrations
    # -----------------------------------------------------------------

    def build_demonstration(
        self,
        concept_names: List[str],
        label: int,
    ) -> str:
        """Format a single training example as a few-shot demonstration.

        Uses the same A/B letter format as the query for consistency.
        """
        letter = "A" if label == 0 else "B"
        concept_list = [c.replace("_", " ").title() for c in concept_names]
        concept_str = ", ".join(concept_list) if concept_list else "No notable features"

        return DEMO_TEMPLATE.format(concepts=concept_str, letter=letter)

    # -----------------------------------------------------------------
    # Full prompt assembly
    # -----------------------------------------------------------------

    def build_prompt(
        self,
        filtered_concepts: Dict[str, Tuple[bool, str, float]],
        demonstrations: Optional[List[str]] = None,
        include_hint: bool = True,
    ) -> str:
        """Assemble the full prompt string.

        Structure:
            1. System instruction (role + constraints)
            2. Clinical reference hint (dermoscopic criteria)
            3. Few-shot demonstrations (retrieved similar cases)
            4. Current case query (concepts + options)
        """
        concept_str = self.build_concept_description(filtered_concepts)
        query = QUERY_TEMPLATE.format(concepts=concept_str)

        if self.prompting_strategy in ("cot", "cot-sc"):
            parts = [SYSTEM_INSTRUCTION_COT]
        else:
            parts = [SYSTEM_INSTRUCTION]

        if include_hint:
            parts.append(CLINICAL_REFERENCE)

        if demonstrations:
            demo_block = "### Reference Cases"
            for demo in demonstrations[: self.num_few_shot]:
                demo_block += "\n" + demo
            parts.append(demo_block)

        parts.append(query)

        return "\n\n".join(parts)

    def build_messages(
        self,
        filtered_concepts: Dict[str, Tuple[bool, str, float]],
        demonstrations: Optional[List[str]] = None,
        include_hint: bool = True,
    ) -> List[Dict[str, str]]:
        """Build structured messages for chat-based APIs (OpenAI / LM Studio).

        Returns a list of {role, content} dicts suitable for
        client.chat.completions.create(messages=...).

        Separating system instruction from user content improves
        adherence for chat-tuned models.
        """
        # System message: role definition (CoT uses reasoning instruction)
        if self.prompting_strategy in ("cot", "cot-sc"):
            system_content = SYSTEM_INSTRUCTION_COT
        else:
            system_content = SYSTEM_INSTRUCTION
        if include_hint:
            system_content += "\n\n" + CLINICAL_REFERENCE

        # User message: demonstrations + current case
        concept_str = self.build_concept_description(filtered_concepts)
        user_parts = []

        if demonstrations:
            demo_block = "### Reference Cases"
            for demo in demonstrations[: self.num_few_shot]:
                demo_block += "\n" + demo
            user_parts.append(demo_block)

        user_parts.append(QUERY_TEMPLATE.format(concepts=concept_str))
        user_content = "\n\n".join(user_parts)

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
