import os
from typing import List
import json

from src.qsgnn_rag.QSGNNRAG import QSGNNRAG
from src.qsgnn_rag.utils.misc_utils import string_to_bool
from src.qsgnn_rag.utils.config_utils import BaseConfig

import argparse

# os.environ["LOG_LEVEL"] = "DEBUG"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

debug_mode = False

import logging

def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    gold_docs = []
    for sample in samples:
        if 'supporting_facts' in sample:  # hotpotqa, 2wikimultihopqa
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample, "`paragraphs` should be in sample, or consider the setting not to evaluate retrieval"
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in gold_paragraphs]

        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)
    return gold_docs

def get_gold_answers(samples):
    gold_answers = []
    for sample_idx in range(len(samples)):
        gold_ans = None
        sample = samples[sample_idx]

        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample['answer'] if 'answer' in sample else sample['gold_ans']
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = set(
                [sample['obj']] + [sample['possible_answers']] + [sample['o_wiki_title']] + [sample['o_aliases']])
            gold_ans = list(gold_ans)
        assert gold_ans is not None
        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]
        assert isinstance(gold_ans, list)
        gold_ans = set(gold_ans)
        if 'answer_aliases' in sample:
            gold_ans.update(sample['answer_aliases'])

        gold_answers.append(gold_ans)

    return gold_answers

def get_all_data(dataset_name: str):
    samples = json.load(open(f"./reproduce/dataset/{dataset_name}_all.json", "r"))
    all_queries = [s['question'] for s in samples]

    gold_answers = get_gold_answers(samples)
    try:
        gold_docs = get_gold_docs(samples, dataset_name)
        assert len(all_queries) == len(gold_docs) == len(gold_answers), "Length of queries, gold_docs, and gold_answers should be the same."
    except:
        gold_docs = None
    
    return samples, all_queries, gold_docs, gold_answers

def main():
    parser = argparse.ArgumentParser(description="HippoRAG retrieval and QA")
    parser.add_argument('--dataset', type=str, default='musique', help='Dataset name')
    parser.add_argument('--llm_base_url', type=str, default='https://api.openai.com/v1', help='LLM base URL')
    parser.add_argument('--llm_name', type=str, default='gpt-4o-mini', help='LLM name')
    parser.add_argument('--embedding_name', type=str, default='nvidia/NV-Embed-v2', help='embedding model name')
    parser.add_argument('--force_index_from_scratch', type=str, default='false',
                        help='If set to True, will ignore all existing storage files and graph data and will rebuild from scratch.')
    parser.add_argument('--force_openie_from_scratch', type=str, default='false', help='If set to False, will try to first reuse openie results for the corpus if they exist.')
    parser.add_argument('--openie_mode', choices=['online', 'offline'], default='online',
                        help="OpenIE mode, offline denotes using VLLM offline batch mode for indexing, while online denotes")
    parser.add_argument('--save_dir', type=str, default='qsgnn_v3_outputs', help='Save directory')
    args = parser.parse_args()

    dataset_name = args.dataset
    save_dir = args.save_dir
    llm_base_url = args.llm_base_url
    llm_name = args.llm_name
    if save_dir == 'qsgnn_v3_outputs':
        save_dir = save_dir + '/' + dataset_name
    else:
        save_dir = save_dir + '_' + dataset_name

    print("begin load data!!!!")

    corpus_path = f"reproduce/dataset/{dataset_name}_corpus.json"
    with open(corpus_path, "r") as f:
        corpus = json.load(f)

    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

    force_index_from_scratch = string_to_bool(args.force_index_from_scratch)
    force_openie_from_scratch = string_to_bool(args.force_openie_from_scratch)

    eval_samples = json.load(open(f"reproduce/dataset/{dataset_name}_eval.json", "r"))

    if debug_mode is True:
        debug_samples = eval_samples[:200]
    else:
        debug_samples = eval_samples
    eval_samples = debug_samples

    eval_queries = [s['question'] for s in eval_samples]

    eval_gold_answers = get_gold_answers(eval_samples)
    try:
        eval_gold_docs = get_gold_docs(eval_samples, dataset_name)
        assert len(eval_queries) == len(eval_gold_docs) == len(eval_gold_answers), "Length of queries, gold_docs, and gold_answers should be the same."
    except:
        eval_gold_docs = None

    def pick_multi_hop_queries(all_queries, gold_docs, gold_answers, hop_num=3):
        query_list = []
        gold_doc_list = []
        gold_answer_list = []
        for query, gold_doc, gold_answer in zip(all_queries, gold_docs, gold_answers):
            if len(gold_doc) == hop_num:
                query_list.append(query)
                gold_doc_list.append(gold_doc)
                gold_answer_list.append(gold_answer)
        return query_list, gold_doc_list, gold_answer_list


    config = BaseConfig(
        save_dir=save_dir,
        llm_base_url=llm_base_url,
        llm_name=llm_name,
        dataset=dataset_name,
        embedding_model_name=args.embedding_name,
        force_index_from_scratch=force_index_from_scratch,  # ignore previously stored index, set it to False if you want to use the previously stored index and embeddings
        force_openie_from_scratch=force_openie_from_scratch,
        rerank_dspy_file_path="src/qsgnn_rag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json",
        retrieval_top_k=200,
        linking_top_k=5,
        max_qa_steps=3,
        qa_top_k=5,
        graph_type="facts_and_sim_passage_node_unidirectional",
        embedding_batch_size=8,
        max_new_tokens=None,
        corpus_len=len(corpus),
        openie_mode=args.openie_mode
    )

    logging.basicConfig(level=logging.INFO)

    qsgnn_rag = QSGNNRAG(global_config=config)

    qsgnn_rag.index(docs)
    print("Index Finished!")
    #### extract multi-hop qa
    # qsgnn_rag.extract_multi_hop_qad()
    # print("Multi-hop QA Extraction Finished!")

    ################### gnn pretraining
    # qsgnn_rag.gnn_pretrain()
    # print("QSGNN Pretrain Finished!")



#################### zero shot eval ####################
# '''
# pretrain best performance:
# Musique: 2-54000
# 2Wiki: 2-18000
# '''

    load_epoch_num = 2
    load_step_num = 54000
    
    two_hop_eval_queries, two_hop_eval_gold_docs, two_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=2)
    qsgnn_rag.gnn_zero_shot_eval(two_hop_eval_queries, two_hop_eval_gold_docs, load_epoch_num, load_step_num)

    three_hop_eval_queries, three_hop_eval_gold_docs, three_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=3)
    qsgnn_rag.gnn_zero_shot_eval(three_hop_eval_queries, three_hop_eval_gold_docs, load_epoch_num, load_step_num)

    four_hop_eval_queries, four_hop_eval_gold_docs, four_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=4)
    qsgnn_rag.gnn_zero_shot_eval(four_hop_eval_queries, four_hop_eval_gold_docs, load_epoch_num, load_step_num)

#################### gnn zero shot eval END ####################

#################### qsgnn fine-tune ###################
    all_samples, all_sample_queries, all_sample_gold_docs, all_sample_answers = get_all_data(dataset_name)

    import random
    def _shuffle_list(queries, gold_docs, answers):
        indices = list(range(len(queries)))
        random.shuffle(indices)
        return [queries[i] for i in indices], [gold_docs[i] for i in indices], [answers[i] for i in indices]

    shuffle_queries, shuffle_docs, shuffle_answers = _shuffle_list(all_samples, all_sample_queries, all_sample_gold_docs)

    print("-------- All Sample Hop Info --------")
    two_hop_queries, two_hop_gold_docs, two_hop_gold_answers = pick_multi_hop_queries(all_samples, all_sample_gold_docs, all_sample_gold_docs, hop_num=2)
    print(f"2-hop sample number is {len(two_hop_queries)}")
    three_hop_queries, three_hop_gold_docs, three_hop_gold_answers = pick_multi_hop_queries(all_samples, all_sample_gold_docs, all_sample_gold_docs, hop_num=3)
    print(f"3-hop sample number is {len(three_hop_queries)}")
    four_hop_queries, four_hop_gold_docs, four_hop_gold_answers = pick_multi_hop_queries(all_samples, all_sample_gold_docs, all_sample_gold_docs, hop_num=4)
    print(f"4-hop sample number is {len(four_hop_queries)}")

    print("--------  Eval Sample Hop Info --------")
    two_hop_eval_queries, two_hop_eval_gold_docs, two_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=2)
    print(f"2-hop sample number is {len(two_hop_eval_queries)}")
    three_hop_eval_queries, three_hop_eval_gold_docs, three_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=3)
    print(f"3-hop sample number is {len(three_hop_eval_queries)}")
    four_hop_eval_queries, four_hop_eval_gold_docs, four_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=4)
    print(f"4-hop sample number is {len(four_hop_eval_queries)}")


    ft_index = []
    for i, q in enumerate(all_sample_queries):
        if q not in eval_queries:
            ft_index.append(i)
    
    ft_samples = [all_samples[i] for i in ft_index]
    ft_queries = [all_sample_queries[i] for i in ft_index]
    ft_gold_docs = [all_sample_gold_docs[i] for i in ft_index]
    ft_gold_answers = [all_sample_answers[i] for i in ft_index]

    print("-------- FT Sample Hop Info --------")
    two_hop_ft_queries, two_hop_ft_gold_docs, two_hop_ft_gold_answers = pick_multi_hop_queries(ft_queries, ft_gold_docs, ft_gold_answers, hop_num=2)
    print(f"2-hop sample number is {len(two_hop_ft_queries)}")
    three_hop_ft_queries, three_hop_ft_gold_docs, three_hop_ft_gold_answers = pick_multi_hop_queries(ft_queries, ft_gold_docs, ft_gold_answers, hop_num=3)
    print(f"3-hop sample number is {len(three_hop_ft_queries)}")
    four_hop_ft_queries, four_hop_ft_gold_docs, four_hop_ft_gold_answers = pick_multi_hop_queries(ft_queries, ft_gold_docs, ft_gold_answers, hop_num=4)
    print(f"4-hop sample number is {len(four_hop_ft_queries)}")

    load_epoch_num = 2
    load_step_num = 54000
    qsgnn_rag.gnn_fine_tune(ft_queries, ft_gold_docs, eval_queries, eval_gold_docs, load_epoch_num, load_step_num)
    print("QSGNN FT Finished!")

#################### qsgnn fine-tune END ###################

##################### qsgnn eval #####################
    load_epoch_num = 2
    load_step_num = 200

    qsgnn_rag.gnn_eval(eval_queries, eval_gold_docs, load_epoch_num, load_step_num)
    qsgnn_rag.gnn_qa(eval_queries, eval_gold_docs, eval_gold_answers, load_epoch_num, load_step_num)
    print("QSGNN Eval Finished!")

    two_hop_eval_queries, two_hop_eval_gold_docs, two_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=2)
    qsgnn_rag.gnn_eval(two_hop_eval_queries, two_hop_eval_gold_docs, load_epoch_num, load_step_num)
    qsgnn_rag.gnn_qa(two_hop_eval_queries, two_hop_eval_gold_docs, two_hop_eval_gold_answers, load_epoch_num, load_step_num)
    print("QSGNN Two Hop Eval Finished!")

    three_hop_eval_queries, three_hop_eval_gold_docs, three_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=3)
    qsgnn_rag.gnn_eval(three_hop_eval_queries, three_hop_eval_gold_docs, load_epoch_num, load_step_num)
    qsgnn_rag.gnn_qa(three_hop_eval_queries, three_hop_eval_gold_docs, three_hop_eval_gold_answers, load_epoch_num, load_step_num)
    print("QSGNN Three Hop Eval Finished!")

    four_hop_eval_queries, four_hop_eval_gold_docs, four_hop_eval_gold_answers = pick_multi_hop_queries(eval_queries, eval_gold_docs, eval_gold_answers, hop_num=4)
    qsgnn_rag.gnn_eval(four_hop_eval_queries, four_hop_eval_gold_docs, load_epoch_num, load_step_num)
    qsgnn_rag.gnn_qa(four_hop_eval_queries, four_hop_eval_gold_docs, four_hop_eval_gold_answers, load_epoch_num, load_step_num)
    print("QSGNN Four Hop Eval Finished!")

##################### qsgnn eval END #####################

if __name__ == "__main__":
    main()
