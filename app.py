import streamlit as st
from workflow import StudyPackWorkflow, WorkflowError

st.set_page_config(page_title="Build Study Pack", page_icon="📚", layout="wide")
st.title("📚 Build Study Pack")
st.write("Generate a personalized study pack through a five-stage AI workflow powered by Groq.")

with st.sidebar:
    st.header("Learner profile")
    level = st.selectbox("Academic level", ["Middle school", "High school", "Undergraduate", "Postgraduate", "Professional"])
    difficulty = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"])
    style = st.selectbox("Learning style", ["Balanced", "Simple explanations", "Examples first", "Concise revision notes"])
    number_of_questions = st.slider("Number of assessment questions", 5, 20, 10)
    include_answers = st.checkbox("Include answer key", value=True)

col1, col2 = st.columns(2)
with col1:
    subject = st.text_input("Subject", placeholder="e.g. Computer Science")
    topic = st.text_input("Topic", placeholder="e.g. Database Normalization")
    objectives = st.text_area("Learning objectives", placeholder="What should the learner know or be able to do?")
with col2:
    prior_knowledge = st.text_area("Prior knowledge", placeholder="What does the learner already know?")
    extra_instructions = st.text_area("Additional instructions", placeholder="Optional instructions for the AI.")

if "study_pack" not in st.session_state:
    st.session_state.study_pack = None
if "workflow_log" not in st.session_state:
    st.session_state.workflow_log = []

if st.button("Generate Study Pack", type="primary", use_container_width=True):
    if not subject.strip() or not topic.strip():
        st.error("Please enter both a subject and a topic.")
    else:
        progress = st.progress(0)
        status = st.empty()
        stages = ["Planning", "Content Generation", "Assessment", "Review", "Refinement"]

        def update_stage(stage, message):
            status.info(f"{stage}: {message}")
            if stage in stages:
                progress.progress((stages.index(stage) + 1) / len(stages))

        try:
            workflow = StudyPackWorkflow()
            with st.spinner("The AI workflow is running. Please wait..."):
                result, log = workflow.run(
                    subject=subject.strip(),
                    topic=topic.strip(),
                    level=level,
                    difficulty=difficulty,
                    learning_style=style,
                    objectives=objectives.strip(),
                    prior_knowledge=prior_knowledge.strip(),
                    extra_instructions=extra_instructions.strip(),
                    question_count=number_of_questions,
                    include_answers=include_answers,
                    on_stage=update_stage,
                )
            st.session_state.study_pack = result
            st.session_state.workflow_log = log
            progress.progress(1.0)
            status.success("Study pack generated successfully.")
        except WorkflowError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

if st.session_state.study_pack:
    pack = st.session_state.study_pack
    st.divider()
    st.header("Generated Study Pack")
    tabs = st.tabs(["Final Study Pack", "Planning", "Content", "Assessment", "Review", "Workflow Log"])
    with tabs[0]:
        st.markdown(pack["final"])
        st.download_button(
            "Download Study Pack (.md)",
            data=pack["final"],
            file_name="personalized_study_pack.md",
            mime="text/markdown",
        )
    with tabs[1]:
        st.markdown(pack["planning"])
    with tabs[2]:
        st.markdown(pack["content"])
    with tabs[3]:
        st.markdown(pack["assessment"])
    with tabs[4]:
        st.markdown(pack["review"])
    with tabs[5]:
        for item in st.session_state.workflow_log:
            st.write(f"**{item['stage']}** — {item['status']}: {item['detail']}")
else:
    st.info("Enter the learner information and click Generate Study Pack.")
