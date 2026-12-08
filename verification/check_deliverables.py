"""核对Markdown结构、图片、输出数据和仓库文件的实际交付状态。"""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    """以明确的计数口径检查报告及实验产物，失败时返回非零退出码。"""
    reports=list((ROOT/'report').glob('*_机器学习实验报告.md')) or [ROOT/'report/实验报告_公开版.md']
    report=reports[0]
    text=report.read_text(encoding='utf-8')
    assert len(re.findall(r'^# ',text,re.M))==1
    assert len(re.findall(r'^## [1-8]\. ',text,re.M))==8
    images=re.findall(r'!\[[^]]*\]\(([^)]+)\)',text)
    assert len(images)==5 and all((report.parent/p).is_file() for p in images)
    body=text[text.index('## 1.'):text.index('## 8.')]
    body=re.sub(r'```[\s\S]*?```','',body)
    body=re.sub(r'!\[[^]]*\]\([^)]*\)','',body)
    count=len(re.findall(r'[\u4e00-\u9fff]',body))
    assert 1500<=count<=3000
    assert text.count('$$')%2==0
    assert len(re.findall(r'(?<!\$)\$(?!\$)',text))%2==0
    public=(ROOT/'report/实验报告_公开版.md').read_text(encoding='utf-8')
    assert not re.search(r'学号：|姓名：',public)
    assert 'https://github.com/Kiitach/machine-learning-housing-price-lab' in text
    for md in (ROOT/'README.md',ROOT/'report/实验报告_公开版.md'):
        for target in re.findall(r'!?\[[^]]*\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
            if not target.startswith(('http:','https:','#')):
                assert (md.parent/target).exists(),(md,target)
    raw=list(csv.DictReader((ROOT/'results/raw_results.csv').open(encoding='utf-8-sig')))
    assert len(raw)==99
    parameters=json.loads((ROOT/'results/model_parameters.json').read_text(encoding='utf-8'))
    assert abs(float(raw[0]['rmse'])-parameters['metrics']['rmse'])<1e-12
    assert parameters['max_parameter_difference']<1e-10
    manifests=json.loads((ROOT/'results/split_manifest.json').read_text(encoding='utf-8'))
    for row in manifests:
        assert set(row['train_ids']).isdisjoint(row['test_ids'])
        assert row['test_ids']==[0,5,10,15,20,25]
    audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/'data/houses.json').read_bytes()).hexdigest()==audit['data_sha256']
    figures=list((ROOT/'results/figures').glob('*.png'))
    screenshots=list((ROOT/'report/assets/screenshots').glob('*.png'))
    assert len(figures)==5 and len(screenshots)==4
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    assert not any(p.startswith(('.venv/','references/offline/')) or '__pycache__' in p for p in tracked)
    result={'report_chinese_characters':count,'count_method':'第1—7节，排除代码块和图片链接，统计汉字；包含标题、表格及图题',
            'report_embedded_images':len(images),'project_screenshots':len(screenshots),
            'experiment_figures':len(figures),'experiment_runs':len(raw),'checks':'passed'}
    (ROOT/'verification/deliverable_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
