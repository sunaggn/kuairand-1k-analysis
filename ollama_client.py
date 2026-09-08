from openai import OpenAI

client = OpenAI(
    base_url="http://10.196.36.246:6666/v1",
    api_key="ollama_local"
)


def query_model(
    system_prompt,
    user_prompt,
    temperature=0.0,
    num_ctx=8192
):
    response = client.chat.completions.create(
        model="qwen3:14b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=temperature,
        extra_body={
            "options": {
                "num_ctx": num_ctx
            }
        }
    )

    return response.choices[0].message.content
    return response_content


if __name__ == "__main__":
    system_prompt = input("System prompt: ")

    while True:
        user_prompt = input("\nUser prompt: ")

        if user_prompt.lower() == "exit":
            print("Exiting...")
            break

        response = query_model(system_prompt, user_prompt)

        print("\nModel response:")
        print(response)