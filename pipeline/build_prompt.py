
# build prompt for llm

def build_prompt(notes_text, transcript_text, paper_text, prereq_math_text):
    # Build the first part (dynamic content) as a normal f-string
    header = f"""You are an expert teaching assistant. 
    Given these materials:

    [Lecture Notes]
    {notes_text}

    [Transcript]
    {transcript_text}

    [Research Paper]
    {paper_text}

    [Prerequisite Math Concepts]
    {prereq_math_text}

    Produce LaTeX formatted lecture notes that:
    - Combine notes + transcript into one coherent text.
    - Insert 'Lecturer Insight' boxes from key points.
    - Add 'Connection to Paper' boxes where relevant.
    - Add 'Prerequisite Math Refresher' boxes for each math concept used.

    For example:
    """

        # Use a raw triple-quoted string for LaTeX example so backslashes aren't escaped
    latex_example = r"""
    \section{Lecture 1}
    Main text here...

    \marginpar{\textbf{Prerequisite Math Refresher:} Definition of eigenvalue}

    \begin{tcolorbox}[title=Lecturer Insight]
    Professor Smith emphasized that...
    \end{tcolorbox}

    \begin{tcolorbox}[title=Connection to Paper]
    This relates to Theorem 2.3 in the paper...
    \end{tcolorbox}

    Use LaTeX environments and margin notes suitable for Overleaf.
    Return only LaTeX.
    """

        # Combine header and latex example
    return header + latex_example