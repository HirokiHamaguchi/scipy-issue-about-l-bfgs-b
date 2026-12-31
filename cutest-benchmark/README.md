# SciPy PR 準備メモ

[対象コミットの PR テンプレート](https://github.com/scipy/scipy/blob/2abb38d46c506749707cc1f00302f8106f9c3eb9/.github/PULL_REQUEST_TEMPLATE.md) に沿った確認事項。数値は [集計レポート](results/summary.md) を参照。

## Reference issue

- [gh-26137](https://github.com/scipy/scipy/issues/26137) を参照。BLAS のスレッド問題も含むため、Issue 全体の解決は主張しない。
- [ilayn 氏の懸念](https://github.com/scipy/scipy/issues/26137#issuecomment-5697689243) は、制約なしの利用頻度が変更を正当化するか。CUTEst は適用範囲と数値挙動の根拠になる。実ユーザーの利用率は推定できない。

## What does this implement/fix?

- 差分は [パッチ](unconstrained_two_loop.patch) の C ファイル1つ。新規ソルバー、Python API の変更、BLAS のスレッド制御は含めない。
- [既存の mainlb](https://github.com/scipy/scipy/blob/2abb38d46c506749707cc1f00302f8106f9c3eb9/scipy/optimize/src/lbfgsb.c#L797-L909) は制約なし・履歴ありでも部分空間の処理に進む。変更後はこの場合だけ two-loop recursion で試行点を求め、formk、cmprlb、subsm を省く。
- 有限境界が1つでもあれば従来の処理を使う。現在の active 変数がゼロというだけでは切り替えない。
- WS/WY は循環順、SY の対角は論理順。既存の WA を再利用し、初期逆ヘッセ近似は I/θ。ラインサーチには従来どおり z = x − Hg を渡す。
- 同じ補正対に対する実数演算上の等価性と、浮動小数点での反復履歴の一致を区別する。省略した分解に固有のリセット経路は通らない。履歴更新、formt、ラインサーチ失敗時の再試行は残る。

## Additional information

1. [固定反復の図](results/quadratics.png) を性能の主な根拠にする。各次元の回数・集計方法は [測定手順](REPRODUCE.md) を併記。100万変数までの結果は収束までの速度を保証しない。
2. [CUTEst 集計](results/summary.md) からデフォルト設定の成功・失敗の組み合わせと、境界ありの一致件数を抜き出す。除外数と理由を残す。実行時間は測定条件とともに示す。
3. 非デフォルト設定の baseline のみ成功した問題、VIBRBEAM の最終目的関数値と勾配の差も示す。異なる局所解への収束や原因は未確認。
4. 両ビルドの scipy.optimize 通常テストと [独自検証](src/validate.py) を区別する。SciPy 全体のテストは未実施。今回の候補に SciPy 側の新規テストは含まない。

## AI Generation Disclosure

[対象コミットの AI 方針](https://github.com/scipy/scipy/blob/2abb38d46c506749707cc1f00302f8106f9c3eb9/doc/source/dev/conduct/ai_policy.rst) を参照。投稿文は本人が作成し、使用したツールと生成・編集範囲を開示する。

- 今回 Codex が行ったパッチ編集は不要な wrk 代入の削除、コメント更新と差分ヘッダーの調整。11月版までの作成過程は投稿者が別途確認する。
- Codex が実験・検証・集計スクリプトと本メモ、実験レポートを作成。コードと数値のレビュー、公開する実験資料のリンク確認は投稿前に行う。
