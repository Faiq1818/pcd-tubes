from typing import cast

import cv2
import numpy as np
import streamlit as st

from visioner.pipeline import DEFAULT_ORDER, STAGES, StageState


def get_order() -> list[str]:
    if "pipeline_order" not in st.session_state:
        st.session_state["pipeline_order"] = list(DEFAULT_ORDER)
    return cast(list[str], st.session_state["pipeline_order"])


def move_stage(key: str, direction: int) -> None:
    order = cast(list[str], st.session_state["pipeline_order"])
    i = order.index(key)
    j = i + direction
    if 0 <= j < len(order):
        order[i], order[j] = order[j], order[i]
        st.rerun()


def render_stage_controls() -> tuple[list[str], dict[str, StageState]]:
    state: dict[str, StageState] = {}
    order = get_order()
    for idx, key in enumerate(order):
        stage = STAGES[key]
        with st.sidebar.container(border=True):
            header = st.columns([3, 1, 1])
            enabled = header[0].checkbox(
                stage["label"],
                value=stage.get("default_enabled", True),
                key=f"{key}_enabled",
                help=stage["help"],
            )
            header[1].button(
                "↑",
                key=f"{key}_up",
                help="Naikkan urutan tahap",
                disabled=idx == 0,
                on_click=move_stage,
                args=(key, -1),
            )
            header[2].button(
                "↓",
                key=f"{key}_down",
                help="Turunkan urutan tahap",
                disabled=idx == len(order) - 1,
                on_click=move_stage,
                args=(key, 1),
            )
            args = [
                st.slider(
                    name,
                    min_value=min_v,
                    max_value=max_v,
                    value=default_v,
                    step=step_v,
                    key=f"{key}_{name}",
                    disabled=not enabled,
                )
                for (name, min_v, max_v, default_v, step_v) in stage["params"]
            ]
        if idx < len(order) - 1:
            st.sidebar.divider()
        state[key] = {"enabled": enabled, "args": args}
    return order, state


def show(label: str, image: np.ndarray) -> None:
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=label, width="stretch")
