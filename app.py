"""Hugging Face Spaces entry point (Spaces runs app.py at the repo root)."""
from captionscope.app.demo import build_demo

demo = build_demo()

if __name__ == "__main__":
    demo.launch()
