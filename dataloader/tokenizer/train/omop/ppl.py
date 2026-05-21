"""
Reference perplexity / n-gram repetition utility (legacy OMOP pipeline).

Computes character n-gram repetition rates for sample sentences and a GPT-2
perplexity example. Standalone; requires `transformers` and `torch`. Downloads
the public GPT-2 checkpoint on first run.
"""
import re
import pandas as pd


def analyze_text_to_row(text: str, n_values: list = [1, 2, 3, 4]):
    tokens = text.split()
    all_alphabets_list = list("".join(re.sub(r'[^가-힣a-zA-Z]', '', token) for token in tokens))
    analysis_result = {
        'text': text,
        'token_count': len(tokens),
        'total_alphabets': len(all_alphabets_list),
    }

    for n in n_values:
        key_name = f'{n}-gram_repetition'
        if len(all_alphabets_list) < n:
            repetition_rate = 0.0
        else:
            ngrams = [tuple(all_alphabets_list[i:i + n]) for i in range(len(all_alphabets_list) - n + 1)]
            total_ngrams = len(ngrams)
            unique_ngrams = len(set(ngrams))
            repetition_rate = 1 - (unique_ngrams / total_ngrams) if total_ngrams > 0 else 0.0
        analysis_result[key_name] = repetition_rate
    return analysis_result


def main():
    data_samples = [
        "안녕하세요, 반갑습니다. 오늘 날씨는 오늘 정말 좋아요!",
        "파이썬은 정말 강력한 프로그래밍 언어입니다. 데이터 분석에 최고입니다.",
        "같은 단어 같은 단어 같은 단어.",
        "짧은 문장.",
        "AI 모델의 성능은 데이터의 양과 질에 크게 좌우됩니다.",
    ]

    all_results = [analyze_text_to_row(s, n_values=[1, 2, 3, 4]) for s in data_samples]
    df = pd.DataFrame(all_results)
    print("✨ n-gram repetition analysis")
    print(df)

    import torch
    import torch.nn.functional as F
    from transformers import GPT2Tokenizer, GPT2LMHeadModel

    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    model.eval()

    text = "The cat sat on the mat"
    input_ids = tokenizer.encode(text, return_tensors='pt')
    labels = input_ids.clone()

    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    log_probs_all = F.log_softmax(shift_logits, dim=-1)
    log_probs_target = torch.gather(log_probs_all, 2, shift_labels.unsqueeze(2)).squeeze(2)
    predicted_tokens = tokenizer.convert_ids_to_tokens(shift_labels.squeeze().tolist())

    print(f"Sentence: '{text}'")
    print("-" * 30)
    total_log_prob = 0.0
    for token, log_prob in zip(predicted_tokens, log_probs_target.squeeze().tolist()):
        print(f"Token: '{token}'\t -> Log_Prob: {log_prob:.4f}")
        total_log_prob += log_prob

    print("-" * 30)
    print(f"Total Log Probability: {total_log_prob:.4f}")
    perplexity = torch.exp(-log_probs_target.mean())
    print(f"Perplexity (PPL): {perplexity:.4f}")


if __name__ == '__main__':
    main()
