import json
from collections import defaultdict

def clean_text(text, max_length=100):
    """清理文本，截断到指定长度"""
    # 移除多余空白字符
    text = ' '.join(text.split())
    # 截断
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text

def display_clusters_summary(input_file, num_questions=10):
    """
    显示聚类结果的摘要信息
    
    Args:
        input_file: clustered_responses.jsonl 文件路径
        num_questions: 要显示的问题数量
    """
    
    print("=" * 80)
    print(f"聚类结果分析 (前 {num_questions} 个问题)")
    print("=" * 80)
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    total_questions = len(lines)
    print(f"总问题数: {total_questions}")
    print()
    
    for i, line in enumerate(lines[:num_questions]):
        data = json.loads(line)
        qid = data['question_id']
        clusters = data['clusters']
        
        print(f"\n{'='*60}")
        print(f"问题 {i+1}: ID = {qid}")
        print(f"簇数量: {len(clusters)}")
        print(f"{'='*60}")
        
        # 统计每个簇的大小
        cluster_sizes = [len(c) for c in clusters]
        print(f"簇大小分布: {cluster_sizes}")
        
        # 详细显示每个簇
        for j, cluster in enumerate(clusters):
            print(f"\n--- 簇 {j+1} (共 {len(cluster)} 个答案) ---")
            
            # 显示该簇的代表性答案（第一个）
            if len(cluster) > 0:
                first_answer = cluster[0]['answer']
                print(f"代表答案: {clean_text(first_answer, 150)}")
                
                # 如果簇有多个答案，显示其他答案的简短版本
                if len(cluster) > 1:
                    print(f"其他 {len(cluster)-1} 个答案:")
                    for k, ans in enumerate(cluster[1:], 1):
                        print(f"  {k}. {clean_text(ans['answer'], 100)}")
        
        print("\n")

def display_clusters_by_answer_type(input_file):
    """
    按答案类型统计分析聚类结果
    """
    print("\n" + "=" * 80)
    print("按答案类型统计")
    print("=" * 80)
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    stats = {
        'single_answer_clusters': 0,  # 只有一个答案的簇
        'multi_answer_clusters': 0,    # 多个答案的簇
        'questions_with_single_cluster': 0,  # 只有一个簇的问题
        'questions_with_multiple_clusters': 0  # 多个簇的问题
    }
    
    cluster_sizes = []
    
    for line in lines:
        data = json.loads(line)
        clusters = data['clusters']
        
        if len(clusters) == 1:
            stats['questions_with_single_cluster'] += 1
        else:
            stats['questions_with_multiple_clusters'] += 1
        
        for cluster in clusters:
            size = len(cluster)
            cluster_sizes.append(size)
            
            if size == 1:
                stats['single_answer_clusters'] += 1
            else:
                stats['multi_answer_clusters'] += 1
    
    print(f"问题统计:")
    print(f"  - 只有一个簇的问题: {stats['questions_with_single_cluster']}")
    print(f"  - 有多个簇的问题: {stats['questions_with_multiple_clusters']}")
    print(f"\n簇统计:")
    print(f"  - 总簇数: {len(cluster_sizes)}")
    print(f"  - 单答案簇: {stats['single_answer_clusters']}")
    print(f"  - 多答案簇: {stats['multi_answer_clusters']}")
    print(f"  - 簇大小分布: 最小={min(cluster_sizes)}, 最大={max(cluster_sizes)}, 平均={sum(cluster_sizes)/len(cluster_sizes):.2f}")

def save_detailed_report(input_file, output_file):
    """
    保存详细的聚类报告到文件
    """
    with open(input_file, 'r') as f_in, open(output_file, 'w', encoding='utf-8') as f_out:
        lines = f_in.readlines()
        
        f_out.write("=" * 100 + "\n")
        f_out.write(f"聚类结果详细报告 (共 {len(lines)} 个问题)\n")
        f_out.write("=" * 100 + "\n\n")
        
        for i, line in enumerate(lines):
            data = json.loads(line)
            qid = data['question_id']
            clusters = data['clusters']
            
            f_out.write(f"\n{'*'*80}\n")
            f_out.write(f"问题 {i+1}: ID = {qid}\n")
            f_out.write(f"簇数量: {len(clusters)}\n")
            f_out.write(f"{'*'*80}\n")
            
            for j, cluster in enumerate(clusters):
                f_out.write(f"\n[簇 {j+1}] 大小: {len(cluster)}\n")
                f_out.write("-" * 50 + "\n")
                
                for k, ans in enumerate(cluster):
                    f_out.write(f"答案 {k+1}: {ans['answer']}\n")
                    f_out.write("-" * 30 + "\n")
            
            f_out.write("\n\n")

# 主程序
if __name__ == "__main__":
    input_file = "clustered_responses.jsonl"
    
    # 显示前10个问题的详细聚类结果
    display_clusters_summary(input_file, num_questions=10)
    
    # 显示统计信息
    display_clusters_by_answer_type(input_file)
    
    # 可选：保存详细报告
    # save_detailed_report(input_file, "./cluster_detailed_report.txt")
    # print("\n详细报告已保存到 cluster_detailed_report.txt")