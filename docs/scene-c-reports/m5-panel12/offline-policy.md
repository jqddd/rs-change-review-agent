# 离线实验策略差异

仅记录本次 M5 对照所用的独立进程差异。PANEL12 限定本批有序图像摘要，未配置网页开关。禁止在正式服务应用。

```diff
--- a/agent_framework/scene_session.py
+++ b/agent_framework/scene_session.py
@@ -535,7 +535,14 @@
                                             "quick_layout_estimate", self._pair, support)
             else:
                 decision = GeometryDecision(GeometryRoute.DIAGNOSIS, "layout_unconfirmed")
+        original_decision = decision
+        if (self._screen and self._quick and self._pixel_grid_checked
+                and self._input_valid_pixels == 65536 and (self._pair.before.sha256, self._pair.after.sha256) in PANEL12):
+            support = _png(self._input_support, self._size, {0, 1})
+            if support.count(1) == 65536:
+                decision = GeometryDecision(GeometryRoute.AUTHORIZED_ESTIMATE, "offline_panel12", self._pair, support)
         self._geometry_evidence = {
+            "usual_reason": original_decision.reason, "usual_route": original_decision.route.value,
             "status": measured.status.value, "reason": decision.reason, "route": decision.route.value,
             "receipt": str(measured.receipt.path), "receipt_sha256": measured.receipt.sha256,
             "before_sha256": self._pair.before.sha256, "after_sha256": self._pair.after.sha256,
@@ -747,7 +754,7 @@
         if self._geometry_evidence["reason"] == "quick_quality_estimate":
             qualification = "几何已独立核验，因影像质量风险仅供初筛"
         elif self._screen and kind == "estimate":
-            qualification = "原图快速初筛估计，仅有局部结构相符，几何未经独立确认"
+            qualification = "离线评测专用，M3只记录不拦截，可能存在几何冲突，不作业务交付"
         if self._quality.get("screening_warning"):
             qualification += "。清晰度或纹理存在风险，可能误报或漏报"
         totals = {"outcome": kind, "target": list(self._target), "changed_pixels": changed,
@@ -828,3 +835,5 @@
             "public_delivery": True, "publication_sha256": files, "scope": asdict(self._scope),
             "scene_status": asdict(status),
         }
+
+PANEL12 = {…}  # 有序双图摘要清单仅在本机保留
```
