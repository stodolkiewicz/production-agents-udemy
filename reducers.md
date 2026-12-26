# Reducery i accumulating state (LangGraph)

## Stan

Graf składa się z węzłów (kroków). Węzły nie przekazują sobie danych bezpośrednio, tylko przez wspólny **stan**. Każdy węzeł czyta stan i zwraca to, co chce w nim zmienić.

## Domyślnie: nadpisywanie

Nowa wartość zastępuje starą. Jeśli `step_one` i `step_two` zapiszą `messages`, zostanie tylko wpis ze `step_two`.

## Reducer

Funkcja, która mówi, jak połączyć starą wartość z nową:

```python
nowa_wartość = reducer(stara_wartość, to_co_zwrócił_węzeł)
```

Przypisuje się go do pola przez `Annotated`:

```python
import operator
from typing import TypedDict, Annotated

class AccumulatingState(TypedDict):
    messages: Annotated[list[str], operator.add]  # listy się sklejają
    count: Annotated[int, operator.add]           # liczby się dodają
```

**Accumulating state** to stan, w którym dzięki reducerom dane narastają. W `reducers_and_accumulating_State.py` po dwóch krokach są dwa wpisy w `messages`, a `count` wynosi `2`.

## Jakie mogą być reducery

`operator` to moduł z biblioteki standardowej Pythona. `operator.add(a, b)` to to samo co `a + b`.

| Reducer | Działanie |
|---|---|
| `operator.add` | dodaje liczby, skleja listy i napisy |
| `operator.or_` | scala słowniki i zbiory |
| `add_messages` | dopisuje wiadomości, a o tym samym `id` podmienia |
| własna funkcja | co chcesz |

`add_messages` pochodzi z `langgraph.graph.message`.

## Dopisywanie intów do listy

Pole ma typ listy, a węzeł zwraca int **w liście** (`[5]`, nie `5`), bo `[] + 5` kończy się `TypeError`.

```python
class State(TypedDict):
    numbers: Annotated[list[int], operator.add]

def step_one(state: State) -> dict:
    return {"numbers": [1]}

def step_two(state: State) -> dict:
    return {"numbers": [2]}
```

`app.invoke({"numbers": []})` zwraca `{'numbers': [1, 2]}`.

## Własny reducer

Dwa argumenty (stara i nowa wartość), zwraca wynik:

```python
def merge_unique(old: list, new: list) -> list:
    return old + [x for x in new if x not in old]

class State(TypedDict):
    tags: Annotated[list[str], merge_unique]
```

```python
def keep_max(old: int, new: int) -> int:
    return max(old, new)

class State(TypedDict):
    best_score: Annotated[int, keep_max]
```

## Węzły równoległe

Jeśli dwa węzły w tym samym kroku zapiszą to samo pole **bez reducera**, LangGraph rzuca `InvalidUpdateError`. Z reducerem łączy obie wartości.

## Overwrite: nadpisanie mimo reducera

```python
from langgraph.types import Overwrite

def step_three(state: AccumulatingState) -> dict:
    return {"messages": Overwrite([])}  # czyści historię
```

Wpięcie do grafu:

```python
graph.add_node("step_three", step_three)
graph.add_edge("step_two", "step_three")
graph.add_edge("step_three", END)  # zamiast step_two -> END
```

## Pułapki

- Pole `int` z reducerem startuje od `0`, a wartość z `invoke` jest dopiero do niego dokładana. Dlatego `operator.mul` daje `0`.
- Wbudowane `max` nie działa jako reducer (`ValueError`). Trzeba je opakować we własną funkcję.
