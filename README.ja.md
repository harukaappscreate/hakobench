# hakobench

[English](README.md) | 日本語

UI・Electron・GPU を使わず、単体 CLI で完結する **AI エージェント専用のヘッドレス 3D（箱＋ローポリ）モデラー＆剛体アニメ＆マルチビュー UV 投影エンジン**です。

* **入力**：AI 向けの簡潔な宣言 JSON（Box-UV キューブ＋`strand` を含む 8 種のローポリ手続き形状、相対配置 `anchor`、左右対称 `mirror_x`、ボーンアニメ、`expect_visible` チェック）、`.bbmodel`、およびリファレンス画像／動画（`png`/`jpg`/`jpeg`/`mp4`・`match` / `project` サブコマンド）
* **自動処理**：Box UV シェルフパッキング（2 の冪サイズ・1px 余白・UV 重複ゼロ）＋ PBR マテリアル統合（`metallic` / `roughness` / `emissive`）＋ 接触グラフ検査 ＋ **Zero-Vision 視覚診断**（6 視点 ID バッファによる隠蔽・埋没・色同化・正面必須チェック）＋ **マルチビュー UV 投影ベイク**（UV チャート自動展開＋2D シルエット位置合わせ＋Z バッファ重み付き合成）
* **出力**：汎用 `.glb`（glTF 2.0・単色 PBR および線形補間 UV テクスチャ対応）・`.bbmodel` 5.0（`cube` / `mesh`＋面別 UV ラウンドトリップ対応）・Zero-GPU 多視点／アニメコマ送り PNG・シルエット＆色差比較シート・展開済み UV アトラス画像・汎用 2D スプライトシート＋Aseprite/AutoSprite 互換 JSON＋アニメーション GIF（`sprite`）・空間＆視覚検査 JSON
* **オフライン・独立実装**：ネットにつながずに動きます。ほかのモデリングソフトのコードは使っていません

> **互換表記について**：本ツールが出力・読み込みする `.bbmodel` / `.glb` はフォーマット互換の非公式独立実装であり、`hakobench` は Blockbench プロジェクトとは無関係です。
>
> **非公式・無保証**：`hakobench` は Pyxel の公式の道具ではありません（`--preset pyxel` は Pyxel 向けに合わせる設定です）。無保証です。自己責任でお使いください。

![examples/ の見本 8 体を hakobench render --lit で描いたもの](docs/examples.png)

*[`examples/`](examples/) の見本 8 体を、`hakobench render --views 4 --lit` 自身で描いたもの（それぞれ斜め上から見た絵だけを並べています）。*

---

## ビルド・インストール

macOS（Apple Silicon）と Linux で確かめています。Windows は試していません。Rust のツール一式が必要です。

### おすすめ：`cargo install`

```sh
cargo install --path .
```

`~/.cargo/bin` に `hakobench` が入るので、どのターミナルからでも使えます（AI エージェントが自分で開いたターミナルも含む）。

### pip（`maturin` 経由）

```sh
pip install .
```

今の Python 環境に `hakobench` が入ります。仮想環境（`.venv`）に入れた場合は、その環境を有効にしている間だけ見つかります。AI エージェントが自分でターミナルを開くときは、場所（例：`.venv/bin/hakobench`）を伝えてください。

### ビルドだけ

```sh
cargo build --release   # 本体：target/release/hakobench
maturin build --release # wheel を単体で作る
```

---

## 対応形状・診断・UV 投影

* **箱プリミティブ（`cube`）**：`fill` / `dots` / `grid` / `legend` によるピクセル描画・JSON で書く模様テクスチャ `pattern`（`brick` レンガ / `tile` タイル / `plank` 板張り / `stripe` 縞 / `noise` ざらつき）・面に PNG/JPEG の画像を貼る `image`（看板・ポスター・ラベル。画像全体か `rect` で一部分。パスは JSON からの相対。長い辺は既定で 256 px まで、細かい文字には `max_px` で 1024 px まで）・自動 Box UV パッキング・`bevel`（角丸）対応。パレットの `metallic` / `roughness` / `emissive` は箱の GLB 材質にもそのまま入る
* **ローポリ手続き形状 9 種**：`cylinder` / `cone`、`sphere`（楕円体）、`capsule`、`torus`、`lathe`（回転体）、`extrude`（平らな輪郭を押し出した立体：切妻屋根・階段・L 字の壁。輪郭に沿って一周する `pattern` も付けられる：瓦の屋根・板張りの丸いふたなど。`open: true` と `thickness` で、開いた線に沿って曲がった板にできる：中が空いたふたなど）、`tube`（曲線チューブ）、および `strand`（三日月／菱形断面の板リボン・毛束形状：`orient_center`・`widths`・`thickness`・`twist`・`subdiv` 対応）＋ `smooth: true | false`・`scale: [sx, sy, sz]`
* **作者とライセンス**：トップレベルの `author` / `license`（例 `"CC0-1.0"`）を GLB の `asset.copyright` に書き出す。アセットパックから 1 個だけ取り出されても、作者とライセンスが残る
* **繰り返し配置**：`repeat` で部品を直線・格子・円・範囲内の散布（乱数の種・`min_gap`・`random_turn`）に並べる
* **影つきの確認画像**：`render --lit` で太陽の光・落ち影・地面を付けて、完成形を判断できる（GLB は変わらない）
* **Zero-Vision 視覚診断（画像トークン不要）**：
  * `lint` が 6 方向ラスタプローブで `hidden_part`（完全隠蔽＋遮蔽パーツ名）・`mostly_buried`・`low_contrast_adjacent`・`pyxel_color_collision`・`expect_visible`（`front` / `any` 必須可視エラー）を数ミリ秒・テキスト JSON のみで検出。アニメで見えてくる部品（開くふたの下の金貨など）は隠れているとは言わない
  * `inspect [--preset pyxel]` が正面アスペクト比・充填率・左右対称スコア・パーツ別可視面と露出率（`front_vis`）を出力
* **Zero-GPU マルチビュー UV 投影（`project`）**：
  * 6 軸法線ごとの接続チャートへ自動 UV 展開し、重なりなしの単一アトラス（`512` / `1024` / `2048` px、4px ブリード余白）へ最適化パッキング
  * 2×2 ターンアラウンドまたは単視点画像と 3D メッシュ間で粗密 2D アフィンシルエット位置合わせ（`--align on`）を実施
  * Z バッファ付きマルチビュー合成（`--mode auto|front|front-back|4view`）・モフォロジー白フチ除去（`--erode`）・知覚色ガード（`--color-guard` / `--guard-exempt`）・除外パーツの Z バッファ膨張によるにじみ抑制（`--exclude-parts` / `--occluder-pad`）に対応
  * 線形補間サンプラ付き `.glb`（`TEXCOORD_0`）および面別 UV 保持の `.bbmodel` 5.0 を出力し、再読込ラウンドトリップにも対応

---

## AI エージェントへの渡し方

`hakobench` は、ターミナルのコマンドを自分で打てる AI エージェント（コーディング用の AI など）向けの道具です。JSON は人が書くのではなく、AI が書きます。「〇〇を作って」と一言頼めば、AI が JSON を書き、ビルドし、検査の結果を読んで、自分で直します。

頼み方の例：

> hakobench を使って、小さな黒猫のマスコットを作って。まず `hakobench spec` を読んで。モデルの JSON を書いたら `hakobench build cat.json --glb cat.glb --bbmodel cat.bbmodel --render cat_4view.png --strict` を実行して、エラーと警告が 0 になるまで JSON を直して。最後に 4 面図の PNG を見せて。
>
> （2D ゲーム用に、任意で）そのあと `hakobench sprite` で、32px・4 方向の歩きスプライトシートと GIF も作って。

### 実際の例：一言で黒猫

hakobench を一度も使ったことのない AI エージェントに、新しいチャットでこれだけ頼みました。

> hakobench を使って黒猫を作って。場所は *（保存先のフォルダ）*

AI は自分で `hakobench spec` を読み、44 部品・11 個のボーン・`idle` / `walk` のアニメつきの JSON を書いて、`lint --strict` がエラー 0・警告 0 になるまで直しました。`.glb`、`.bbmodel`（Blockbench で開けます）、確認用の PNG も書き出しています。その JSON は手を加えずに [`examples/kuroneko.json`](examples/kuroneko.json) に入れてあります。下の絵は、その JSON を今の版で描き直したものです（`render --views 4 --lit`）。

![AI が作った黒猫：斜め・正面・横・真上](docs/kuroneko_4view.png)

AI がすること：

1. 短い仕様（`hakobench spec`。約 1,600 語で、そのまま動く見本と全部のキーの説明つき）か、JSON Schema（`hakobench spec --schema`）を読む
2. JSON を書いて、まとめて書き出す：
   ```sh
   hakobench build model.json \
     --glb out.glb \
     --bbmodel out.bbmodel \
     --render out_4view.png \
     --strip walk:4:out_walk_strip.png \
     --strict
   ```
3. `build` / `lint` / `inspect` が返す **Zero-Vision の JSON**（隠れた部品・浮いた部品・色が近い部品・見えるはずの部品が見えない、など）を読んで、数ミリ秒ずつ直す。PNG は最後に見るだけ
4. （任意）2×2 の 4 面図をモデルに貼る。並びは 左上 正面・右上 背面・下 2 つが右と左。`render --views 4` の確認用の絵（斜め・正面・横・真上）はここでは使えない。モデル自身の 4 面図に色を塗りたいときは、`hakobench render model.json --views ref -o turnaround_2x2.png` から始める：
   ```sh
   hakobench project turnaround_2x2.png model.json \
     --mode auto --atlas-size 1024 \
     --glb model_proj.glb --bbmodel model_proj.bbmodel --render model_proj_4view.png
   ```
5. （任意）同じモデルから 2D ゲーム用のスプライトを書き出す（[`sprite`](#2d-スプライトシートアニメーション-gif-出力sprite)）：
   ```sh
   hakobench sprite model.json --anim walk --frames 4 --dirs 4 --cell 32 \
     --shade toon -o model_walk.png --gif model_walk.gif
   ```

チャットだけの AI（ターミナルを使えない AI）でも、`spec` の出力をチャットに貼り、AI が書いた JSON を保存して自分で `build` を実行し、結果を貼り返す、という形で使えます。

---

## サブコマンド一覧

| コマンド | 用途 |
|---|---|
| `hakobench spec [--schema]` | AI 向けの圧縮仕様書（または JSON Schema）を出力 |
| `hakobench build <in.json\|-> ...` | AI JSON から `.glb` / `.bbmodel` / 多視点 PNG / コマ送り PNG を生成（`--strict` は `lint` と同じ `--profile` / `--min-severity` で絞れる） |
| `hakobench pack <folder> -o <out_folder> [--strict] [--min-severity ...] [--require author,license] [--size 256] [--cols 4] [--lit]` | フォルダの JSON をまとめてビルドし（`--require author,license` で作者・ライセンスが空のモデルを止める）、アセットパック用に GLB・ラベルなしの斜め上からの絵・一覧（作者・ライセンス・寸法 m・三角形数・GLB の大きさ・結果の `catalog.csv` / `.md` / `.json` と、全部の絵を並べた `catalog.png`）を書き出す |
| `hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]` | `.bbmodel` をヘッドレスで `.glb` へ変換 |
| `hakobench render <in.json\|in.bbmodel> -o <out.png> [--views 4\|6\|ref] [--anim name] [--time sec] [--frames N] [--lit] [--outline auto\|on\|off] [--bones] [--size 512] [--preset pyxel]` | Zero-GPU CPU レンダラで多視点 PNG またはコマ送り PNG を生成 |
| `hakobench inspect <in.json\|in.bbmodel> [--preset pyxel]` | 寸法・三角形数・ボーン数・アニメ一覧・Zero-Vision 視覚指標を出力 |
| `hakobench lint <in.json\|in.bbmodel> [--preset pyxel] [--profile full\|scene] [--min-severity high\|medium\|low] [--strict]` | 宙浮き・めり込み・隠蔽・色同化・必須パーツ可視・UV 整合・回転の中心・知らないキー（打ち間違い）・任意プリセット適合を検査。警告ごとに重要度（`severity`）、`counts` に件数。大きな場面は `--profile scene` で重要な警告だけを先に出す |
| `hakobench match <media.(png\|jpg\|jpeg\|mp4\|mov\|webm)> [<in.json\|in.bbmodel>] ...` | リファレンス画像／動画のパレット・輪郭抽出、または 4 面図／ターンテーブル動画とのシルエット IoU・色差比較を実行（`--sheet` / `--diff` で比較画像、動画は `ffmpeg` 連携） |
| `hakobench project <media.(png\|jpg\|jpeg)> <in.json\|in.bbmodel> ...` | 正面・背面・4 面図画像から自動展開 UV アトラスへテクスチャ投影ベイクを実行（`--mode` / `--bake` / `--align` / `--erode` / `--atlas-size` / `--exclude-parts` / `--occluder-pad` / `--color-guard`） |
| `hakobench sprite <in.json\|in.bbmodel\|-> -o <out.png> ...` | 1/2/4/8 方向の 2D スプライトシート（`--cell` / `--view` / `--shade` / `--outline` / `--inner-outline` / `--ssaa` / `--palette`）＋ Aseprite / AutoSprite JSON ＋確認用アニメ `--gif` を生成 |

### 2D スプライトシート＆アニメーション GIF 出力（`sprite`）

AI が 3D 造形とボーンアニメを直接作ったうえで、`sprite` により複数方向（`1`/`2`/`4`/`8`）や複数アニメ（`--anims`）の 2D スプライトシートを数ミリ秒で一括焼き出しできます（キャラの頭身や服装がフレーム間でブレず、とくにゲーム実寸の `32`〜`96` px で効果を発揮します。セル指定は `8`〜`512` px 対応）。

```sh
hakobench sprite examples/santa_claus.json \
  --anim walk --frames 4 --view topdown --dirs 4 \
  --cell 32 --shade toon --outline dark --inner-outline dark \
  -o santa_4dir.png --gif santa_4dir.gif
```

![上のコマンドで作った、4 方向に歩くサンタ（--gif-scale 3 で 3 倍表示）](docs/santa_walk.gif)

* **足元固定の正射影フレーミング**：全コマ・全方向で共通スケール＆接地揃えを行い、歩行時の上下ブレを防止。
* **2×2 カバレッジ SSAA**：`128` px 以下では既定で `--ssaa 2` が有効になり、2 値透過のまま細い剣や尻尾・紐が点線に途切れるのを防止。
* **出力**：Aseprite JSON array 形式（既定・`duration` ミリ秒＆`frameTags` 付き）または AutoSprite 互換 JSON（`--atlas-format autosprite`）と、依存ゼロで生成する無限ループの確認用アニメ `--gif` に対応。

---

## リファレンス生成プロンプト集（`prompts/`）

* `prompts/turnaround_4view.txt` — 2×2 正投影 4 面図シート用テンプレート（`<SUBJECT>` 差し替え式）
* `prompts/turntable_mp4.txt` — 360° 正投影ターンテーブル動画用テンプレート（`<SUBJECT>` 差し替え式）
* `prompts/showcase_subjects.md` — キャラ・メカ・乗り物・クリーチャーのオリジナル `<SUBJECT>` 5 例

---

## サンプルモデル（`examples/`）

* `examples/clockwork_owl.json` — 天球儀フクロウ・オートマタ（胸部アストロラーベ＆ぜんまい回転付き）
* `examples/teapot_airship.json` — ティーポット錬金飛行船（両舷ローター回転＆木造ゴンドラ付き）
* `examples/cyber_maiden.json` — Box-UV＋ローポリ複合のサイバー少女キャラ（ドット絵顔・ポニーテール・`walk` アニメ付き）
* `examples/kitsune_automaton.json` — 折り紙装甲の狐オートマタ（キツネ面・背面吊り下げ提灯・4 本尻尾＋`idle`/`walk` アニメ付き）
* `examples/santa_claus.json` — ローポリ・サンタ＆プレゼント袋（`walk` アニメ付き）
* `examples/reindeer_sleigh.json` — 赤鼻のトナカイ＆プレゼント積載ソリ（`trot` アニメ付き）
* `examples/xmas_tree_lantern.json` — 角丸雪台座＋オーナメント付きツリー＆揺れる六角ランタン（`glow_sway` アニメ付き）
* `examples/kuroneko.json` — 赤い首輪と鈴の黒猫（`idle` / `walk` アニメ付き）。AI が一言の頼みから書いたもの（[実際の例](#実際の例一言で黒猫)）
* `examples/brick_shop.json` — レンガの店（`extrude` の切妻屋根と階段、`pattern` の壁・扉・日よけ・舗装、`repeat` の街灯と散らばった木箱。`render --lit` で見るのがおすすめ）

```sh
hakobench build examples/santa_claus.json \
  --glb santa_claus.glb \
  --bbmodel santa_claus.bbmodel \
  --render santa_claus_4view.png \
  --strip walk:4:santa_claus_walk_strip.png \
  --preset pyxel \
  --strict
```

`santa_claus`・`reindeer_sleigh`・`xmas_tree_lantern` の 3 体は Pyxel 向けで、`--preset pyxel --strict` を通ります。ほかのキャラクター 4 体は汎用のモデル（三角形 約 2,300〜3,000）なので、`--strict` は通りますが、Pyxel 向けの警告（三角形 1,000 以下のおすすめなど）が出ます。`brick_shop` は `--strict` を通ります。`--preset pyxel` では、模様のアトラスが 512 px で Pyxel のおすすめ（256 px 以下）より大きいという警告が出ます。

---

## 向いている用途と限界

### 向いている用途
* **デフォルメ・ローポリ／箱系アセット**：レトロ 3D キャラ、マスコット、メカ、オートマタ、乗り物、クリーチャー、ジオラマ／ゲーム用プロップなど、ローポリやおもちゃ風の造形そのものが持ち味になるモデル。
* **UV 投影によるイラスト表現の強化**：正投影 2×2 ターンアラウンド画像と組み合わせることで、表情・衣装模様・グラデーション・質感を編集可能なローポリ＋ボーン構造のままテクスチャとして焼き付けられます。
* **AI エージェントによる高速ヘッドレス生成**：GPU や GUI なしで、宣言 JSON やリファレンス画像からミリ秒単位で反復し、汎用 `.glb`（glTF 2.0）と `.bbmodel` 5.0 を一括出力できます（`--preset pyxel` は任意オプション）。
* **静止画メイン＋動画オプション**：`match` / `project` は外部依存ゼロの 2×2 正投影 4 面図（`png`/`jpg`）を主軸としつつ、静止画 4 面図で角度ごとのポーズ崩れが起きやすい場合のシルエット比較用に 360° ターンテーブル動画（`.mp4`/`.mov`/`.webm`・`ffmpeg` 連携）も任意サポートしています。
* **GUI ツールへの引き継ぎ**：出力される `.bbmodel` はボーン階層・アニメーション・マテリアル・投影 UV アトラスを保持するため、仕上げの微調整や加筆修正を Blockbench 等へそのまま引き継げます。

### 限界（対象外）
* **ニューラル有機スカルプトではない**：メッシュ造形は引き続き手続きプリミティブ（`cube` / `sphere` / `capsule` / `lathe` / `tube` / `strand` 等）の組み合わせに基づくため、シルエット再現度はベースメッシュ側の作り込みに依存します（複雑な布のしわや写実人体・精密な彫刻形状の自動復元は対象外）。
* **投影品質は正投影の整合性と位置合わせに依存**：強いパースのかかったイラストや、正面・側面・背面間でポーズや頭身がずれた 4 面図、背面パーツが密着して遮蔽される構成では、境界伸びや回り込みを防ぐために `--mode front-back`・`--exclude-parts`・`--occluder-pad` 等の調整や Blockbench での手直しが必要になります。
* **投影したあとの lint**：`lint` は隣り合う部品を、元の素材の色で比べます。そのため投影した `.bbmodel` では、貼った絵が問題なくても `low_contrast_adjacent` の警告が出て、`--strict` を通らないことがあります。
* **細かさの上限**：`seg` は 256、`rings` は 128、`tube_seg` は 128 まで。三角形は 1 部品 20 万、モデル全体（ローポリ部分）で 100 万までです。書き間違いでメモリを使い切らないための上限です。
* **剛体アニメーションのみ**：アニメーションはボーン階層ごとの剛体変換（回転・移動）であり、頂点ウェイトによる柔らかいスキニング変形には非対応です。
* **使い分けの目安**：1 枚絵から高精細な写実／ハイポリ・フィギュア造形を直接生成したい場合は、ニューラル Image-to-3D（TRELLIS、Hunyuan3D 等）や汎用スカルプト／キャラ制作ツール（Blender、VRoid 等）との併用・使い分けを推奨します。

---

## ライセンス

MIT License — [LICENSE](LICENSE)（`Copyright (c) 2026 haruka_apps`）
