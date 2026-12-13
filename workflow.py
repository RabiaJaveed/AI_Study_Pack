import os
import time
from openai import OpenAI


class WorkflowError(Exception):
    """Raised when a required workflow stage cannot be completed."""


class StudyPackWorkflow:
    """
    Five-stage sequential AI workflow:
    Planning -> Content Generation -> Assessment -> Review -> Refinement.

    Groq exposes an OpenAI-compatible API. The OpenAI Python client is configured
    with Groq's base URL, so only a GROQ_API_KEY is required.
    """

    def __init__(self, model=None, max_retries=2):
        api_key = os.getenv("GROQ_API_KEY")
        try:
            import streamlit as st
            if not api_key:
                api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            pass

        if not api_key:
            raise WorkflowError(
                "GROQ_API_KEY is missing. Set it as an environment variable "
                "or add it to Streamlit Secrets."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.max_retries = max_retries
        self.log = []

    def _call_stage(self, stage, system_prompt, context, on_stage=None, max_tokens=3000):
        if on_stage:
            on_stage(stage, "In progress")

        last_error = None
        for attempt in range(1, self.max_retries + 2):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": context},
                    ],
                    temperature=0.4,
                    max_tokens=max_tokens,
                )
                output = response.choices[0].message.content
                if not output or not output.strip():
                    raise ValueError("The model returned an empty response.")

                self.log.append({
                    "stage": stage,
                    "status": "success",
                    "detail": f"Completed on attempt {attempt}.",
                })
                if on_stage:
                    on_stage(stage, "Completed")
                return output.strip()

            except Exception as exc:
                last_error = exc
                self.log.append({
                    "stage": stage,
                    "status": "retry" if attempt <= self.max_retries else "failed",
                    "detail": f"Attempt {attempt}: {exc}",
                })
                if attempt <= self.max_retries:
                    time.sleep(min(2 ** (attempt - 1), 4))

        raise WorkflowError(
            f"{stage} failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def run(
        self, subject, topic, level, difficulty, learning_style,
        objectives="", prior_knowledge="", extra_instructions="",
        question_count=10, include_answers=True, on_stage=None
    ):
        self.log = []
        learner_context = f"""
STUDENT PROFILE
Subject: {subject}
Topic: {topic}
Academic level: {level}
Difficulty: {difficulty}
Learning style: {learning_style}
Learning objectives: {objectives or "Create suitable topic-level objectives."}
Prior knowledge: {prior_knowledge or "Not specified."}
Additional instructions: {extra_instructions or "None."}
"""

        # STAGE 1: PLANNING
        planning = self._call_stage(
            "Planning",
            "You are an instructional designer. Create a focused learning plan. "
            "Include learning outcomes, prerequisites, ordered subtopics, study sequence, "
            "and likely misconceptions. Use clear Markdown.",
            learner_context + "\nCreate the personalized learning plan.",
            on_stage,
            max_tokens=2200,
        )

        # STAGE 2: CONTENT GENERATION - receives planning output
        content = self._call_stage(
            "Content Generation",
            "You are an expert tutor. Create accurate and understandable study notes. "
            "Include explanations, examples, key terms, a summary, and a glossary. "
            "Follow the supplied learning plan and learner level.",
            learner_context + "\nLEARNING PLAN:\n" + planning
            + "\nNow create the study content aligned with this plan.",
            on_stage,
            max_tokens=4000,
        )

        # STAGE 3: ASSESSMENT - receives plan and content
        assessment_context = (
            learner_context
            + f"\nCreate {question_count} assessment questions. "
            + f"Include answer key: {include_answers}.\n"
            + "\nLEARNING PLAN:\n" + planning
            + "\nSTUDY CONTENT:\n" + content
        )
        assessment = self._call_stage(
            "Assessment",
            "You are an assessment specialist. Create a balanced assessment aligned "
            "with the learning outcomes and notes. Include clear instructions and a mix "
            "of suitable question types. If requested, put answers and explanations in "
            "a separate answer-key section.",
            assessment_context,
            on_stage,
            max_tokens=3000,
        )

        # STAGE 4: REVIEW - checks all previous outputs
        review = self._call_stage(
            "Review",
            "You are a strict academic quality reviewer. Check accuracy, clarity, "
            "completeness, level appropriateness, objective alignment, ambiguity, "
            "and consistency between notes and questions. Return PASS or NEEDS REVISION, "
            "list issues, and give specific corrections. Do not rewrite the pack.",
            learner_context + "\nPLAN:\n" + planning
            + "\nCONTENT:\n" + content
            + "\nASSESSMENT:\n" + assessment,
            on_stage,
            max_tokens=2200,
        )

        # STAGE 5: REFINEMENT - uses review feedback to produce final pack
        final_pack = self._call_stage(
            "Refinement",
            "You are an expert academic editor. Refine the complete study pack using "
            "the review findings. Correct issues, improve clarity, preserve useful content, "
            "and return one complete Markdown document with Learning Plan, Study Notes, "
            "Assessment, Answer Key if requested, and Revision Checklist.",
            learner_context + "\nDRAFT PLAN:\n" + planning
            + "\nDRAFT CONTENT:\n" + content
            + "\nDRAFT ASSESSMENT:\n" + assessment
            + "\nREVIEW FINDINGS:\n" + review,
            on_stage,
            max_tokens=5000,
        )

        return {
            "planning": planning,
            "content": content,
            "assessment": assessment,
            "review": review,
            "final": final_pack,
        }, self.log
