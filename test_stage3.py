from src.generation import answer_question

def show(q, history=None):
    r = answer_question(q, history)
    print(f"\nQ: {q}")
    print(f"A: {r['answer']}")
    print(f"   found={r['found']}  reason={r['reason']}  sources={r['sources']}")
    return r

# In the PDF
show("What is the minimum attendance required?")
show("How is the value of K chosen in K-Means?")
show("What is the penalty for late assignments?")

# NOT in the PDF: one blocked by the distance gate, one by the LLM
show("What is the capital of France?")
show("What is the instructor's email address?")

# Follow-up using chat history
h = []
r1 = show("Who teaches the course?", h)
h += [{"role": "user", "content": "Who teaches the course?"},
      {"role": "assistant", "content": r1["answer"]}]
show("Where are their office hours held?", h)