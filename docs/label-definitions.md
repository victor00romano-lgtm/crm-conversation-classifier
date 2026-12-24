# Label definitions (customer profile per conversation)

Business: online courses. Customer service over WhatsApp. The conversations are in Portuguese, so label values and example messages are kept in Portuguese.

## General rules
- Label the **customer**, using only what is written in the conversation. No guessing about what "must" have happened, and no outside knowledge (CRM, funnel stage, purchase history).
- A sale counts only if it was closed **inside** the excerpt (payment confirmed or enrollment released). A previous purchase mentioned by the customer does not count.
- Positive sentiment requires explicit satisfaction or enthusiasm. Polite thanks are neutral.
- Ignore export noise (footers, file names and sizes). Audio messages appear as [AUDIO] and files as [ARQUIVO]; do not guess their content.
- If speakers are not marked, use context to identify the customer. If that is not possible, note the case and do not guess.
- Several topics: pick the dominant one (main reason for contact). On a tie, the last one.
- In doubt between two values, apply the field's tie-break. If still in doubt, pick the most conservative value and note the case.

## intencao (main intent)
| Value | Use when |
|---|---|
| compra (purchase) | wants to buy or enroll, or is deciding on a course |
| duvida_produto (product question) | asks about content, syllabus, format, price or teacher, without deciding yet |
| suporte_pos_venda (after-sales support) | already bought and needs help: access, platform, certificate, material, invoice |
| reclamacao (complaint) | expresses dissatisfaction without asking to cancel |
| cancelamento (cancellation) | asks to cancel or get a refund |
| informacao_geral (general information) | general question (exam, tips) not tied to buying or support |
| outro (other) | none of the above |

Tie-breaks: complains and asks to cancel = cancelamento. Asks the price and shows intent to buy = compra; only asks the price = duvida_produto. A student asking about a new course is duvida_produto or compra, not suporte_pos_venda.

## etapa_funil (funnel stage at the start of the excerpt)
Label the state the customer arrived in. What happened afterwards goes in `desfecho`.

| Value | Use when |
|---|---|
| curioso (curious) | exploring, generic questions, no comparison or request for conditions |
| considerando (considering) | asks for price or conditions, compares courses, asks for a sample |
| pronto_para_comprar (ready to buy) | asks for a payment link, sends a receipt, or says they will pay |
| cliente_ativo (active customer) | the conversation is about something already bought |
| perdido (lost) | refuses, gives up, bought elsewhere, or disappears after an explicit objection |

Tie-breaks: a student who wants to buy something new is labeled by the buying signals, not cliente_ativo. Interest with no sign of a decision is considerando.

## objecao_principal (explicit obstacle to buying or staying)
| Value | Use when |
|---|---|
| preco (price) | finds it expensive, asks for a discount or installments |
| pagamento (payment) | cannot pay: card declined, method not accepted, slow confirmation |
| tempo (time) | no time to study, access duration, exam date |
| confianca (trust) | doubts that it works, quality, teacher, guarantee |
| necessidade (need) | unsure it is needed: exam not announced yet, already has material |
| concorrente (competitor) | mentions another course or teacher as an alternative |
| nenhuma (none) | no stated obstacle (includes support and questions without resistance) |
| outra (other) | a stated obstacle that is none of the above |

Tie-break: with several objections, pick the one the customer repeats or the one that actually blocks the decision. Do not infer an objection that was not put into words. Asking for faster service is not an objection unless the customer ties it to buying or staying.

## sentimento (customer's final sentiment, at the end of the excerpt)
| Value | Use when |
|---|---|
| negativo | explicit irritation, frustration, complaint or hostile irony |
| neutro | informative, no explicit emotion; plain courtesy, "ok", "thanks" |
| positivo | explicit satisfaction, enthusiasm or thanks beyond courtesy |

A question or insistence alone is neutral. Thanks followed by a complaint is negative if the complaint dominates.

## urgencia (urgency)
| Value | Use when |
|---|---|
| alta (high) | a short deadline is mentioned, something could be lost, or there is a problem that blocks studying now |
| media (medium) | wants it solved now or is waiting for an answer, with no deadline |
| baixa (low) | informative conversation, no deadline, no hurry |

Business rule: every appeal request (against an answer key, grade or exam result) is `alta`, because the appeal window is short.

## desfecho (outcome at the end of the excerpt)
Pick one, in this order of priority:
- `venda` (sale): payment, enrollment or order confirmed inside the excerpt.
- `em_processo` (in progress): something is still pending and needs follow-up: an unanswered question, a promised action, a payment in course, "I'll think about it".
- `suporte` (support): a support request handled inside the excerpt, without a sale. Sending a link or guidance about a free course or material also counts.
- `sem_venda` (no sale): **only** with an explicit refusal, or a long visible silence after several attempts by the attendant.

An "ok", "thanks" or emoji after the answer leaves nothing pending. A started purchase with no visible payment is `em_processo`. `desfecho` is independent of `intencao`.

## Conversations split into windows
- The labeling unit is the chunk: label only what is visible in it.
- All chunks of a conversation go to the same split, never both reference and training.

## Synthetic examples
Invented conversations, shown with the fields other than `desfecho`.

1. Customer: "Oi, o curso cobre o edital do TRT?" (Does the course cover this exam?) Attendant: "Cobre sim." Customer: "Quanto custa? Tem parcelado?" (How much? Installments?)
   `duvida_produto, considerando, nenhuma, neutro, baixa`
2. Customer: "Achei caro, o do outro professor esta mais barato." (Too expensive, another teacher is cheaper.) Discount offered. Customer: "Manda o link que eu pago hoje, a prova e semana que vem." (Send the link, the exam is next week.)
   `compra, pronto_para_comprar, preco, neutro, alta`
3. Customer: "Paguei agora, segue o comprovante." (Just paid, here is the receipt.) Attendant: "Confirmado, acesso liberado!" Customer: "Obrigada!"
   `compra, pronto_para_comprar, nenhuma, positivo, media`
4. Customer: "Nao consigo entrar ha dois dias, ja paguei e a prova e sexta." (Locked out for two days, exam on Friday.) Attendant: "Vou verificar."
   `suporte_pos_venda, cliente_ativo, nenhuma, negativo, alta`
5. Customer: "Quero cancelar e receber o estorno, nao tenho tempo." (I want a refund, I have no time.)
   `cancelamento, cliente_ativo, tempo, neutro, media`

## Pilot
Two annotators labeled 30 conversations. Their disagreements were turned into the rules above before the reference set was used.
