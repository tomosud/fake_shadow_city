# UE 5.9 へ移すとき

印: 【公式】【論文】は開いて確かめた資料、【ソース】は UE 5.9 のエンジンソースで読んだもの、【推測】は判断。**UE での実行確認はしていません。**

## 結論

通常のマテリアルが標準ノードで読める距離場は Global Distance Field (GDF) だけ。部品ごとの MDF は C++ のパスで先に解き、画面テクスチャでマテリアルへ渡すのが現実的。この試作の「画面で先に解く」はその形に合わせてある。

## 対応表

| この試作 | UE |
|---|---|
| マスごとの 33 float | Custom Primitive Data は float4×9 = 36 float なので入る【ソース】。プリミティブ単位なので、ISM の 1 個ずつには分けられない |
| 繰り返し部品の配置ごとの灯 | Per Instance Custom Data。1 インスタンス最大 255 float、ピクセル用の取得関数もある【ソース】 |
| MDF のアトラス | UE が持つものを使う。`UE::FXRenderingUtils::DistanceFields::SetupObjectBufferParameters / SetupAtlasParameters` が公開されていて、Niagara が使っている【ソース】 |
| 遮蔽の先行計算 | SceneViewExtension。`PreRenderBasePass_RenderThread` で解いてレンダーターゲットに書き、マテリアルで読む。ただしこの関数にはビューも深度も渡らず、深度の公開された取り方は未確認 |
| 代わりの形 | `PostRenderBasePassDeferred_RenderThread` で遮蔽と加算をまとめて行う。ビューと SceneTextures が渡るので素直だが、「マテリアルの中で照らす」形からは外れる |
| 「粗い距離場」モード | DistanceToNearestSurface（GDF）【[公式](https://dev.epicgames.com/documentation/en-us/unreal-engine/utility-material-expressions-in-unreal-engine)】。C++ なしで試せる最小の形。面の上では自分を拾うので始点を浮かせる |

- Nanite は Opaque と Masked のみ【[公式](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine)】。Custom Primitive Data を禁じる記述は見つからなかったが、実機は未確認
- 照明を Emissive に入れると Lumen のカードにも取り込まれる【ソース】。カード撮影時は画面の遮蔽テクスチャと位置が合わないので、分岐して影なしか GDF にする必要がある【推測】
- 半透明は深度の下描きに入らないので、画面の遮蔽テクスチャは使えない【推測】

## 先行例との比較

| 例 | 同じ所 | 違う所 |
|---|---|---|
| [Distance Field Shadows](https://dev.epicgames.com/documentation/en-us/unreal-engine/distance-field-soft-shadows-in-unreal-engine)【公式】 | 円錐の近似、半解像度と深度つき拡大 | UE はライト単位。こちらは 2 灯分を 1 枚にまとめる |
| [Capsule Shadows](https://dev.epicgames.com/documentation/en-us/unreal-engine/capsule-shadows-overview-in-unreal-engine)【公式】 | 半解像度、深度つき拡大 | 遮蔽物がカプセル。変形する人物はこちらの考え方が要る |
| [MegaLights](https://dev.epicgames.com/documentation/en-us/unreal-engine/megalights-in-unreal-engine)【公式】 | 画素あたりの費用を固定する | 灯を確率で選ぶので上限が無い。代わりにデノイズが要る。5.9 はハードウェアレイトレーシング必須 |
| [Lumen の Detail Tracing](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)【公式】 | 個別の MDF をたどる | カメラの升目で間引く。こちらはライトの範囲で間引く |
| [Clustered Shading](https://www.cse.chalmers.se/~uffe/clustered_shading_preprint.pdf)【論文】 | 小さな灯が大量 | 画面の塊ごとに一覧を作るので灯数の上限が無い |
| [Unity URP の Forward](https://docs.unity3d.com/6000.1/Documentation/Manual/urp/lighting/light-limits-in-urp.html) | 物ごとに灯数を制限（最大 9 灯） | 影の持ち方 |
| [ToyShop の雨の街 (ATI, 2006)](https://advances.realtimerendering.com/s2006/Chapter3-Artist-Directable_Real-Time_Rain_Rendering_in_City_Environments.pdf) | 光源ごとの板を伸ばして濡れた路面の反射にする | こちらは板の中で GGX と遮蔽を計算する |

軟影の縞を減らす最接近点の推定は [Inigo Quilez の解説](https://iquilezles.org/articles/rmshadows/)にある Aaltonen の方法。

## 次に効きそうな改善

1. 遮蔽 2 チャンネルはそのままで、灯の一覧を Clustered に替え、画素ごとに寄与の大きい 2 灯だけ影を解く。マスの継ぎ目と灯数の問題が根から消える
2. 動く人物をカプセルで落とす
3. 灯の重なりが多い場面だけ MegaLights 型（確率的に選んでデノイズ）
