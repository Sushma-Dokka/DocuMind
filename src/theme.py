"""Dark mode: CSS layered over the light theme while the sidebar switch is on."""

DARK_CSS = """
<style>
.stApp, [data-testid="stHeader"], [data-testid="stBottom"],
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background-color: #12101C !important; color: #ECEAF6 !important;
}
[data-testid="stSidebar"] { background-color: #1B1829 !important; }
.stApp :is(p, li, label, h1, h2, h3, h4, h5, summary, td, th, small, strong) {
    color: #ECEAF6 !important;
}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] :is(p, li, span),
.stApp .stMarkdownColoredText, [data-testid="stFileUploaderDropzone"] :is(span, small, div) {
    color: #B9B4D0 !important; opacity: 1 !important;
}
.stApp h1 span { color: #B7ACFF !important; }
.stApp [data-testid="stIconMaterial"] { color: #CFC9EA; }
.stApp button, [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details,
[data-testid="stExpander"] summary, [data-testid="stChatInput"] > div,
[data-testid="stPopoverBody"], [data-baseweb="popover"] :is(div, ul, li),
[data-testid="stFileChip"], [data-testid="stFileUploaderFile"] {
    background-color: #25213A !important; color: #ECEAF6 !important;
    border-color: #453F66 !important;
}
[data-testid="stChatInput"] div { background-color: #25213A !important; }
[data-testid="stChatInput"] textarea, .stApp input {
    color: #ECEAF6 !important; -webkit-text-fill-color: #ECEAF6 !important;
    caret-color: #ECEAF6;
}
[data-testid="stChatInput"] textarea::placeholder { -webkit-text-fill-color: #ABA6C3 !important; }
[data-testid="stChatMessage"] { background-color: #1B1829 !important; }
[data-testid="stAlertContainer"] { background-color: #252B45 !important; }
.stApp .stMarkdownBadge { background-color: #322C4E !important; color: #CFC9EA !important; }
[data-testid="stFileChip"] * , [data-testid="stFileUploaderFile"] * { color: #ECEAF6 !important; }
[data-testid="stJson"] { filter: invert(0.9) hue-rotate(180deg); }
[class*="st-key-card"] { border-color: #453F66 !important; background-color: #1B1829; }
.stApp button[data-variant="pills"][aria-pressed="true"] { background-color: #6D5EF5 !important; border-color: #B7ACFF !important; }
hr { border-color: #453F66 !important; }
</style>
"""
