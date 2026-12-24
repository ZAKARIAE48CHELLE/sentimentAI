import streamlit as st

from avis_ui.client import ApiError
from avis_ui.fmt import esc
from avis_ui.session import call, is_admin
from avis_ui.widgets import api_errors, local_date, show_error

ROLES = {"analyst": "analyste", "admin": "administrateur"}
FLASH, FORM = "users_flash", "users_form_id"
COLUMNS = [1, 3, 2, 2, 3, 2]

if not is_admin():  # the API refuses anyway
    st.error("Cette page est réservée aux administrateurs.")
    st.stop()


def create_form() -> None:
    form_id = st.session_state.get(FORM, 0)  # a new id empties the form, only after a success
    with st.form(f"create_user_{form_id}"), st.container(horizontal=True, vertical_alignment="bottom"):
        username = st.text_input("Identifiant", max_chars=50, key=f"new_username_{form_id}")
        password = st.text_input("Mot de passe (8 car. min.)", type="password", max_chars=72, autocomplete="new-password", key=f"new_password_{form_id}")
        role = st.selectbox("Rôle", list(ROLES), format_func=ROLES.get, key=f"new_role_{form_id}")
        submitted = st.form_submit_button("Créer", type="primary")
    if not submitted:
        return
    try:
        call("POST", "/admin/users", json={"username": username, "password": password, "role": role})
    except ApiError as e:
        show_error(e)
        return
    st.session_state[FLASH] = f"Utilisateur « {esc(username)} » créé."
    st.session_state[FORM] = form_id + 1
    st.rerun()


def user_row(u: dict) -> None:
    cells = st.columns(COLUMNS, vertical_alignment="center")
    values = [str(u["id"]), esc(u["username"]), ROLES.get(u["role"], u["role"]),
              ":green-badge[actif]" if u["is_active"] else ":gray-badge[inactif]", local_date(u["created_at"])]
    for cell, value in zip(cells, values):
        cell.markdown(value)
    if cells[-1].button("Désactiver" if u["is_active"] else "Réactiver", key=f"toggle_user_{u['id']}"):
        with api_errors():
            call("PATCH", f"/admin/users/{u['id']}", json={"is_active": not u["is_active"]})
            st.rerun()


st.title("Utilisateurs")
st.caption("Comptes et rôles des personnes qui utilisent l'outil.")
if flash := st.session_state.pop(FLASH, None):
    st.success(flash)
create_form()
with api_errors():
    users = call("GET", "/admin/users")
    for cell, head in zip(st.columns(COLUMNS), ("Id", "Identifiant", "Rôle", "Statut", "Créé le", "Action")):
        cell.markdown(f"**{head}**")
    for u in users:
        user_row(u)
