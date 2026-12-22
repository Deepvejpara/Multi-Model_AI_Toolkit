"""
terminal_chat.py — Task 2 Terminal Multi-Turn Chatbot.
Demonstrates statelessness, sliding-window history trimming, and streaming TTFT vs total time.
"""

import argparse
import time
import tiktoken
from llm_client import chat, trim_history, ProviderError


def count_history_tokens(messages) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return sum(len(enc.encode(str(m.get("content", "")))) + 4 for m in messages)


def main():
    parser = argparse.ArgumentParser(description="Multi-Provider Terminal Chatbot (Task 2)")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openai"])
    parser.add_argument("--max-turns", type=int, default=5, help="Keep last N user/assistant turns")
    parser.add_argument("--no-stream", action="store_true", help="Disable streaming")
    args = parser.parse_args()

    messages = [{"role": "system", "content": "You are a concise, helpful Data Science tutor."}]
    print(f"=== Terminal Chatbot | Provider: {args.provider} | Max Turns: {args.max_turns} ===")
    print("Type 'quit' to exit, 'reset' to clear history, or 'switch <provider>' to change provider.\n")

    provider = args.provider
    turn = 0
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "reset":
            messages = messages[:1]
            turn = 0
            print("[History cleared — model has no memory of previous turns]\n")
            continue
        if user_input.lower().startswith("switch "):
            new_p = user_input.split(" ", 1)[1].strip().lower()
            if new_p in ("gemini", "groq", "openai"):
                provider = new_p
                print(f"[Switched provider to {provider}]\n")
            continue

        turn += 1
        messages.append({"role": "user", "content": user_input})
        trimmed = trim_history(messages, max_turns=args.max_turns)
        tok_in = count_history_tokens(trimmed)

        try:
            t0 = time.perf_counter()
            if args.no_stream:
                res = chat(provider, trimmed, stream=False, task="terminal_chat")
                reply = res["content"]
                total_t = res["latency_sec"]
                print(f"AI ({provider}): {reply}")
                print(f"   [Turn {turn} | Resent msgs: {len(trimmed)} | ~Prompt tokens: {tok_in} | Total: {total_t:.2f}s]\n")
            else:
                print(f"AI ({provider}): ", end="", flush=True)
                ttft = None
                chunks = []
                for chunk in chat(provider, trimmed, stream=True, task="terminal_chat"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)
                total_t = time.perf_counter() - t0
                reply = "".join(chunks)
                print(
                    f"\n   [Turn {turn} | Resent msgs: {len(trimmed)} | ~Prompt tokens: {tok_in} | "
                    f"TTFT: {(ttft or 0):.2f}s | Total: {total_t:.2f}s]\n"
                )
            messages.append({"role": "assistant", "content": reply})
        except ProviderError as pe:
            print(f"[ERROR] {pe}\n")
            messages.pop()


if __name__ == "__main__":
    main()
