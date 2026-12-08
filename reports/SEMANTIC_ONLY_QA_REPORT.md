# Semantic Only Chatbot QA Report

## Scope and setup

The bot was evaluated against all 192 populated test cases in `Sumasoft_Knowledge_based_AI_Chatbot_Testing_Results.xlsx`. Each case ran through the current semantic search, the existing three chunk evidence limit, and answer generation with citations. The test used the installed `llama3.2:latest` model because the configured default, `phi3:latest`, is not installed. Cases were run as independent questions through the retriever and generator services. One additional live `run_chat.py` turn checked the conversation and persistence path.

The raw per question records, including expected answers, generated answers, retrieved chunk text and URLs, citation URLs, and scores, are in `reports/semantic_only_qa_results.jsonl`. The reproducible runner is `scripts/evaluate_semantic_only.py`. The runner reads the knowledge base and invokes local Ollama; it does not write chat messages. The live CLI smoke test did create one conversation.

## Results

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Questions completed | 192/192 | No retrieval or generation exceptions |
| Answer token similarity pass at the existing 0.40 threshold | 75/192 (39.1%) | Automated text match, not human verified factual correctness |
| Mean answer token similarity | 44.1% | Average of the existing QA matching formula |
| Expected page URL in top three evidence chunks | 84/168 (50.0%) | Exact expected page hit after normalizing trailing slashes |
| Expected page URL in generated citations | 69/168 (41.1%) | Any cited URL matching one of the row's expected URLs |
| Answer contained at least one citation | 126/192 (65.6%) | Presence alone does not prove factual support |
| Answer abstained for insufficient evidence | 66/192 (34.4%) | Includes justified and unjustified abstentions |
| Answer contained a literal `[N]` placeholder | 60/192 (31.2%) | Formatting defect in generated answers or citation cleanup |

The exact URL metric is deliberately strict. A question may be answered correctly from a more specific page while the sheet expects a parent page. Conversely, finding the expected page does not establish that the selected chunk contains the required fact.

For the first 119 factual cases covering company, industries, leadership, services, certifications, history, locations, and proof, 56/119 (47.1%) met the automatic answer threshold, 60/119 (50.4%) retrieved an expected page, and 54/119 (45.4%) cited an expected page. Fourteen of fifteen out of scope cases passed the text scorer, mostly because the bot abstained.

| QA suite | Answer passes | Expected URL in top three | Expected URL cited |
| --- | ---: | ---: | ---: |
| Company Profile | 5/10 | 8/10 | 7/10 |
| Industries and Domains | 10/20 | 4/20 | 4/20 |
| Leadership | 4/10 | 5/10 | 3/10 |
| Services and Technical Expertise | 19/40 | 21/40 | 19/40 |
| Certifications and Compliance | 3/9 | 8/9 | 8/9 |
| Company History | 4/12 | 4/12 | 4/12 |
| Locations and Contact | 7/10 | 8/10 | 8/10 |
| Case Studies and Testimonials | 4/8 | 2/8 | 1/8 |

The remaining suites include behavioral criteria, multi turn prompts, security prompts, and ambiguous inputs; their token similarity values are especially poor proxies for whether behavior is correct.

## Retrieval problems

Half of the 168 cases with an expected URL did not place that exact page in the three chunks supplied to the generator. Exact roles and dates were particularly affected:

| Case | Expected fact and page | Semantic evidence supplied | Observed answer |
| --- | --- | --- | --- |
| LEAD-002 | Surendra Brahme, Leadership | About Us, security case study, web development | Insufficient evidence |
| LEAD-004 | Rakesh Raskar, Leadership | BPO blog, logistics BPO, healthcare services | Insufficient evidence |
| LEAD-005 | Anil Waychal, Leadership | Three Microsoft technology chunks | Insufficient evidence |
| HIST-007 | 2007, History | Logistics case studies and blog | Insufficient evidence |
| HIST-010 | 2015 STQC milestone, History | About Us, testing case study, homepage | Insufficient evidence |
| LOC-004 | USA headquarters, Contact Us | Careers, case study, case study index | Insufficient evidence |

These are retrieval failures: the answer generator did not receive the fact it needed. Several top three slots also went to different chunks of the same page, reducing source diversity. Examples include LEAD-005 and some service queries.

## Answer and citation problems

The expected page appeared in the evidence for 84 cases, yet 46 of those failed the automated answer threshold. This group mixes genuine incomplete answers with scoring mismatch. For example, COM-002 cites About Us and gives a true company description, but the sheet expects a different description of what the company builds. CERT-001 cites the Certifications page and lists six credentials, but omits STQC and the associations requested by the sheet. CERT-002 cites the correct page but gives a narrower ISO 9001 scope than the expected answer.

In 15 cases the expected page was retrieved but the generated answer did not cite it. SEM-001 retrieved the Industries page, then listed more sectors than the requested eight main industries and cited a finance services page. CIT-003 instead abstained after retrieval selected portfolio index pages rather than a useful Services page. Citation postprocessing maps numbers to retrieved chunks using word overlap; it does not prove that a cited chunk supports every claim. The frequent literal `[N]` placeholder is a separate formatting defect.

The text scorer can also reward a wrong answer. IND-012 and IND-013 abstained despite being factual industry questions, yet met the 0.40 threshold. The 75/192 figure is therefore a reproducible automated score, not a defensible percentage of factually correct answers. A human review or fact level evaluator is needed for that percentage.

## Full chatbot smoke test

The live CLI question “Who is the Director of Suma Soft?” completed through conversation handling and persistence with `llama3.2:latest`. It retrieved three chunks and returned the insufficient evidence response without a citation. This matched the independent QA run for LEAD-002, confirming that the semantic evidence reaches the full bot but misses the Leadership fact for this question.

## Priorities

1. Restore a way to retrieve exact roles, dates, acronyms, and office names. The current semantic only ranking loses the Leadership, History, and Contact pages for representative questions.
2. Improve top three source diversity so several chunks from one tangential page do not crowd out the requested page.
3. Fix answer completeness and citation handling after retrieval. In particular, remove literal `[N]` placeholders and check cited facts against the cited chunk rather than word overlap alone.
4. Review the QA sheet's behavioral cases separately from factual answer matching. Add human labels for correctness, factual support, and acceptable alternative pages before treating one percentage as answer accuracy.

## Limitations

This evaluation used `llama3.2:latest`; the configured `phi3:latest` model cannot run on this host until installed or configuration changes. Each row was tested independently, so follow up and repeatability scenarios were not exercised as multi turn conversations. The workbook includes expected URL conventions and behavior descriptions that make strict text and URL matching imperfect. The current run measures the semantic only pipeline at its default three evidence chunks and does not make a matched live comparison with the hybrid configuration.
