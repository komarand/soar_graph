import logging
from langgraph.graph import StateGraph, END
from .state import SoarState
from .nodes import (
    propose_node, 
    select_node, 
    apply_node, 
    resolve_impasse_node, 
    reflect_and_store_node
)

logger = logging.getLogger("SOAR_Agent.Graph")

def route_after_select(state: SoarState):
    """Маршрутизатор: куда идти после выбора оператора."""
    if state.get("impasse"):
        logger.info("[ROUTER] SELECT -> RESOLVE IMPASSE")
        return "resolve_impasse"
    logger.info("[ROUTER] SELECT -> APPLY")
    return "apply"

def route_after_apply(state: SoarState):
    """Маршрутизатор: куда идти после выполнения действия."""
    if state.get("is_done"):
        logger.info("[ROUTER] APPLY -> REFLECT (Цель достигнута)")
        return "reflect_and_store"
    logger.info("[ROUTER] APPLY -> PROPOSE (Продолжение цикла)")
    return "propose"

def build_soar_graph():
    """Сборка и компиляция графа LangGraph."""
    logger.info("Сборка графа LangGraph (SOAR Architecture)...")
    
    workflow = StateGraph(SoarState)

    # 1. Добавляем узлы
    workflow.add_node("propose", propose_node)
    workflow.add_node("select", select_node)
    workflow.add_node("apply", apply_node)
    workflow.add_node("resolve_impasse", resolve_impasse_node)
    workflow.add_node("reflect_and_store", reflect_and_store_node)

    # 2. Определяем точку входа
    workflow.set_entry_point("propose")

    # 3. Добавляем жесткие и условные ребра
    workflow.add_edge("propose", "select")
    
    workflow.add_conditional_edges(
        "select", 
        route_after_select, 
        {"resolve_impasse": "resolve_impasse", "apply": "apply"}
    )
    
    workflow.add_edge("resolve_impasse", "propose")
    
    workflow.add_conditional_edges(
        "apply", 
        route_after_apply, 
        {"reflect_and_store": "reflect_and_store", "propose": "propose"}
    )
    
    workflow.add_edge("reflect_and_store", END)

    # Компилируем и возвращаем готового агента
    return workflow.compile()

# Инициализация агента при импорте модуля
soar_agent = build_soar_graph()