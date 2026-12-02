from nm_main_words import main, section_words

TEX = r"""\abstract{Not counted here.}
\section{Background}
One two three. % a comment is not counted
\section{Methods}
Methods words are left out.
\section{Results}
Four \cite{a} five.
\begin{figure}[H]\caption{Legend words left out.}\label{fig:x}\end{figure}
\todo{Author note {nested} left out.}
\section{Discussion}
Six seven.
\section{Conclusions}
Eight.
\section*{List of abbreviations}
"""


def test_counts_only_nature_methods_main_text_and_applies_the_limit(tmp_path):
    sw = section_words(TEX)
    # section titles count as one word each, as in check_conversion
    assert sw == {"Background": 4, "Methods": 6, "Results": 3, "Discussion": 3, "Conclusions": 2}
    p = tmp_path / "m.tex"
    p.write_text(TEX)
    assert main(["--tex", str(p), "--limit", "12"]) == 0
    assert main(["--tex", str(p), "--limit", "11"]) == 1
