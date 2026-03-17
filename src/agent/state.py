from typing import TypedDict, List, Dict, Any, Optional

class SoarState(TypedDict):
    """
    Структура состояния агента, передаваемая между узлами LangGraph.
    Легковесная рабочая память: тяжелые объекты хранятся в Redis по session_id.
    """
    goal: str
    session_id: str
    
    # SOAR-специфичные поля
    proposed_operators: List[Dict[str, Any]]
    selected_operator: Optional[Dict[str, Any]]
    impasse: bool
    impasse_reason: Optional[str]
    
    # Эпизодическая память и контроль цикла
    trajectory: List[str]
    is_done: bool
    final_result: Optional[str]