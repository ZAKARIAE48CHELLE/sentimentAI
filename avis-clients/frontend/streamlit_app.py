"""Entry point: sign-in gate and navigation. Run with `streamlit run streamlit_app.py`."""
from pathlib import Path

import streamlit as st

from avis_ui import style
from avis_ui.client import ApiError
from avis_ui.fmt import esc
from avis_ui.session import current_user, is_admin, login, logout
from avis_ui.widgets import show_error

st.set_page_config(page_title="Avis clients", page_icon=":material/reviews:", layout="wide")
style.apply()
PAGES = Path(__file__).parent / "app_pages"  # absolute: the app is also launched from the repo root (Streamlit Cloud)


def login_form() -> None:
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.markdown(":blue-badge[:material/insights: SentimentAI] :violet-badge[:material/public: Jumeau numérique]")
        st.title("Avis clients")
        st.markdown("Le sentiment de vos clients, classé et suivi au jour le jour.")
        if notice := st.session_state.get("login_notice"):
            st.warning(notice)
        with st.form("login"):
            st.subheader("Connexion")
            username = st.text_input("Identifiant", autocomplete="username")
            password = st.text_input("Mot de passe", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Se connecter", type="primary")
        if not submitted:
            return
        if not username or not password:
            st.error("Saisissez votre identifiant et votre mot de passe.")
            return
        try:
            login(username, password)
        except ApiError as e:
            show_error(e)
            return
        st.rerun()


def user_panel() -> None:
    user = current_user()
    with st.sidebar:
        st.caption(":material/insights: SENTIMENTAI")
        st.markdown(f"**{esc(user['username'])}**  \n{'administrateur' if is_admin() else 'analyste'}")
        st.button("Déconnexion", icon=":material/logout:", on_click=logout)


pages = [
    st.Page(PAGES / "classer.py", title="Classer un avis", icon=":material/rate_review:", default=True,
            help="Analysez le sentiment d'un avis ou comparez les modèles."),
    st.Page(PAGES / "import_csv.py", title="Import CSV", icon=":material/upload_file:", url_path="import",
            help="Classez un fichier CSV d'avis en une fois."),
    st.Page(PAGES / "statistiques.py", title="Statistiques", icon=":material/bar_chart:",
            help="Répartition et évolution du sentiment sur les avis observés."),
    st.Page(PAGES / "jumeau.py", title="Jumeau numérique", icon=":material/sync:",
            help="État observé, tendance projetée, alertes et scénarios hypothétiques."),
    st.Page(PAGES / "historique.py", title="Historique", icon=":material/history:",
            help="Toutes les prédictions enregistrées, filtrables et exportables."),
    st.Page(PAGES / "modele.py", title="Modèle", icon=":material/model_training:",
            help="Performances des versions de modèle sur le même jeu de test."),
]
signed_in = current_user() is not None
if is_admin() or not signed_in:  # signed out: registered (hidden) so that a bookmarked URL still opens after sign-in
    pages.append(st.Page(PAGES / "utilisateurs.py", title="Utilisateurs", icon=":material/group:",
                         help="Comptes et rôles des personnes qui utilisent l'outil."))

page = st.navigation(pages, position="sidebar" if signed_in else "hidden")
if signed_in:
    user_panel()
    page.run()
else:
    login_form()
