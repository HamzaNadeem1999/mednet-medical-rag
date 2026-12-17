"""Check your AWS (and optional Azure) setup before running the app.

Run:  python check_setup.py

It sends one tiny request to each model, which costs a fraction of a cent.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # load .env before boto3 looks for credentials

import boto3  # noqa: E402

import rag  # noqa: E402

# (text to look for in the error, what to do about it). The first match wins.
HINTS = [
    ("Unable to locate credentials",
     "No AWS credentials found. Run `aws configure`, or add AWS_ACCESS_KEY_ID and "
     "AWS_SECRET_ACCESS_KEY to your .env file."),
    ("InvalidClientTokenId", "AWS doesn't recognise your access key. Check AWS_ACCESS_KEY_ID."),
    ("UnrecognizedClientException", "AWS doesn't recognise your access key. Check AWS_ACCESS_KEY_ID."),
    ("SignatureDoesNotMatch", "Your secret key is wrong. Check AWS_SECRET_ACCESS_KEY."),
    ("ExpiredToken", "Your AWS session has expired. Sign in again (for example `aws sso login`)."),
    ("on-demand throughput",
     "This model must be called through an inference profile. Use the ID with the "
     "`us.` or `global.` prefix in .env."),
    ("use case details",
     "Anthropic's one-time use-case form hasn't been submitted for this account. Submit it "
     "(see the README), wait about 15 minutes, then run this again."),
    ("marked by provider as Legacy",
     "This model is Legacy and only open to accounts already using it. Pick another model ID in .env."),
    ("AccessDeniedException",
     "Your AWS user isn't allowed to use this model. Give it Bedrock permissions (for example "
     "the AmazonBedrockFullAccess policy), and open the model in the Bedrock console once; "
     "Anthropic models may ask for a short use-case form."),
    ("ResourceNotFoundException",
     "This model isn't available in your region or account. Check AWS_REGION and the model IDs in .env."),
    ("ValidationException", "Bedrock rejected the request. Check the model ID and AWS_REGION in .env."),
    ("Could not connect", "No connection to AWS. Check your internet connection or VPN."),
]


def hint_for(error: Exception) -> str:
    text = f"{type(error).__name__}: {error}"
    return next((hint for key, hint in HINTS if key in text), "")


def check(label: str, action) -> bool:
    try:
        result = action()
    except Exception as error:
        first_line = (str(error).splitlines() or [""])[0][:200]
        print(f"  FAIL  {label}\n        {type(error).__name__}: {first_line}")
        hint = hint_for(error)
        if hint:
            print(f"        Fix: {hint}")
        return False
    print(f"  OK    {label}: {result}")
    return True


def main() -> None:
    region = rag._region()
    print(f"\nChecking MedChat setup (AWS region: {region})\n")

    if not check("AWS credentials", lambda: boto3.client("sts", region_name=region).get_caller_identity()["Arn"]):
        print("\nFix your AWS credentials first, then run this again.\n")
        return

    embedding_model = os.getenv("BEDROCK_EMBEDDING_MODEL") or rag.DEFAULT_EMBEDDING_MODEL
    results = [
        check(
            f"Embeddings ({embedding_model})",
            lambda: f"{len(rag.get_embeddings().embed_query('test'))}-number vector",
        )
    ]
    for name in rag.available_models():
        results.append(
            check(
                f"{name} ({rag.model_id(name)})",
                lambda name=name: repr(rag.get_chat_model(name).invoke("Reply with just the word OK.").text.strip()[:60]),
            )
        )

    if all(results):
        print("\nEverything works. Start the app with:  streamlit run app.py\n")
    else:
        print("\nFix the FAIL lines above and run this again. The app works with whichever models pass.\n")


if __name__ == "__main__":
    main()
