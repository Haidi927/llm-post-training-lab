SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "End your response with the final numerical answer "
    "in the format: #### answer"
)

def messages(question):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]
