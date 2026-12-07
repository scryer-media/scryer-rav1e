// SPDX-License-Identifier: BSD-2-Clause

use super::*;

enum Decision {
  Leaf(PartitionParameters),
  Node(PartitionType, Vec<Decision>),
}

// The entropy checkpoints cover CDFs and above/left contexts. Candidate
// encodes also mutate these spatial prediction inputs inside the parent.
struct PredictionCheckpoint<T: Pixel> {
  pixels: [Vec<T>; 3],
  blocks: Vec<Block>,
  coded: Vec<CodedBlockInfo>,
  motion: Vec<Vec<MEStats>>,
  code_deltas: bool,
  qc: QuantizationContext,
}

impl<T: Pixel> PredictionCheckpoint<T> {
  fn new(
    ts: &TileStateMut<T>, cw: &ContextWriter, bo: TileBlockOffset,
    size: BlockSize,
  ) -> Self {
    let mut blocks = Vec::new();
    let mut coded = Vec::new();
    let mut motion = vec![Vec::new(); ts.me_stats.len()];
    let xs = bo.0.x..(bo.0.x + size.width_mi()).min(ts.mi_width);
    for y in bo.0.y..(bo.0.y + size.height_mi()).min(ts.mi_height) {
      blocks.extend_from_slice(&cw.bc.blocks[y][xs.clone()]);
      coded.extend_from_slice(&ts.coded_block_info[y][xs.clone()]);
      for (dst, src) in motion.iter_mut().zip(&ts.me_stats) {
        dst.extend_from_slice(&src[y][xs.clone()]);
      }
    }
    let pixels = std::array::from_fn(|p| {
      let plane = &ts.rec.planes[p];
      if plane.is_null() {
        return Vec::new();
      }
      let area = Self::area(bo, size, plane.plane_cfg);
      plane.subregion(area).rows_iter().flatten().copied().collect()
    });
    Self {
      blocks,
      coded,
      motion,
      pixels,
      code_deltas: cw.bc.code_deltas,
      qc: ts.qc,
    }
  }

  fn area(bo: TileBlockOffset, size: BlockSize, cfg: &PlaneConfig) -> Area {
    Area::BlockRect {
      bo: bo.0,
      width: (size.width() >> cfg.xdec).max(4),
      height: (size.height() >> cfg.ydec).max(4),
    }
  }

  fn restore(
    &self, ts: &mut TileStateMut<T>, cw: &mut ContextWriter,
    bo: TileBlockOffset, size: BlockSize,
  ) {
    cw.bc.code_deltas = self.code_deltas;
    ts.qc = self.qc;
    let xs = bo.0.x..(bo.0.x + size.width_mi()).min(ts.mi_width);
    for (row, y) in
      (bo.0.y..(bo.0.y + size.height_mi()).min(ts.mi_height)).enumerate()
    {
      let range = row * xs.len()..(row + 1) * xs.len();
      cw.bc.blocks[y][xs.clone()].copy_from_slice(&self.blocks[range.clone()]);
      ts.coded_block_info[y][xs.clone()]
        .copy_from_slice(&self.coded[range.clone()]);
      for (dst, src) in ts.me_stats.iter_mut().zip(&self.motion) {
        dst[y][xs.clone()].copy_from_slice(&src[range.clone()]);
      }
    }
    for (plane, pixels) in ts.rec.planes.iter_mut().zip(&self.pixels) {
      if pixels.is_empty() {
        continue;
      }
      let area = Self::area(bo, size, plane.plane_cfg);
      let mut region = plane.subregion_mut(area);
      let width = region.rect().width;
      for (dst, src) in region.rows_iter_mut().zip(pixels.chunks_exact(width))
      {
        dst.copy_from_slice(src);
      }
    }
  }
}

struct PartitionSearch<'a, 'tile, 'context, T: Pixel, W: Writer> {
  fi: &'a FrameInvariants<T>,
  ts: &'a mut TileStateMut<'tile, T>,
  cw: &'a mut ContextWriter<'context>,
  pre: &'a mut W,
  post: &'a mut W,
  inter: &'a InterConfig,
  bottom_up: bool,
}

impl<T: Pixel, W: Writer> PartitionSearch<'_, '_, '_, T, W> {
  fn candidates(
    &self, bo: TileBlockOffset, size: BlockSize,
  ) -> ArrayVec<PartitionType, 10> {
    let sampling = self.fi.sequence.chroma_sampling;
    let legal = |&s: &PartitionType| {
      s.legal(size, bo, self.ts.mi_width, self.ts.mi_height, sampling)
    };
    let can_stop = legal(&PARTITION_NONE);
    #[cfg(test)]
    if let Some((target, shape)) = self.fi.config.forced_partition {
      if size > target || size == target && !legal(&shape) {
        return [PARTITION_SPLIT].into_iter().collect();
      } else if size == target {
        return [shape].into_iter().collect();
      }
    }
    if size > self.fi.partition_range.max {
      return [PARTITION_SPLIT].into_iter().collect();
    }
    if can_stop && size <= self.fi.partition_range.min {
      return [PARTITION_NONE].into_iter().collect();
    }
    // SAH: svt_aom_set_nsq_geom_ctrls and set_nsq_search_ctrls enable all legal shapes.
    ALL_PARTITIONS.into_iter().filter(legal).collect()
  }

  fn write_shape(
    &mut self, bo: TileBlockOffset, size: BlockSize, shape: PartitionType,
  ) {
    if size.width() >= 8 {
      let w =
        if self.cw.bc.cdef_coded { &mut *self.post } else { &mut *self.pre };
      self.cw.write_partition(w, bo, shape, size);
    }
  }

  fn leaf(
    &mut self, bo: TileBlockOffset, size: BlockSize, shape: PartitionType,
    cached: Option<&PartitionParameters>, stats: Option<&mut EncoderStats>,
  ) -> PartitionParameters {
    self.cw.bc.blocks.for_each(bo, size, |b| b.partition = shape);
    let vertical = matches!(shape, PARTITION_VERT_A | PARTITION_VERT_B);
    for plane in &mut self.ts.rec.planes {
      plane.vertical_partition_order = vertical;
    }
    let mode = if let Some(mode) = cached {
      mode.clone()
    } else {
      // SAH: md_encode_block decides each child with its own reconstructed neighbors.
      let deltas = self.cw.bc.code_deltas;
      self.cw.bc.partition_already_coded = true;
      let mode =
        rdo_mode_decision(self.fi, self.ts, self.cw, size, bo, self.inter);
      self.cw.bc.partition_already_coded = false;
      self.cw.bc.code_deltas = deltas;
      mode
    };
    if !mode.pred_mode_luma.is_intra() {
      save_block_motion(
        self.ts,
        size,
        bo,
        mode.ref_frames[0].to_index(),
        mode.mvs[0],
      );
    }
    encode_block_with_modes(
      self.fi,
      self.ts,
      self.cw,
      self.pre,
      self.post,
      size,
      bo,
      &mode,
      RDOType::PixelDistRealRate,
      stats,
    );
    for plane in &mut self.ts.rec.planes {
      plane.vertical_partition_order = false;
    }
    mode
  }

  fn children(
    &self, bo: TileBlockOffset, size: BlockSize, shape: PartitionType,
  ) -> ArrayVec<(TileBlockOffset, BlockSize), 4> {
    // SAH: svt_aom_encode_sb skips any final strip whose origin is outside the frame.
    shape
      .layout(bo, size)
      .into_iter()
      .filter(|(pos, _)| {
        pos.0.x < self.ts.mi_width && pos.0.y < self.ts.mi_height
      })
      .collect()
  }

  fn trial(
    &mut self, bo: TileBlockOffset, size: BlockSize, shape: PartitionType,
  ) -> Decision {
    self.write_shape(bo, size, shape);
    let mut children = Vec::new();
    // libaom: rd_pick_rect_partition, rd_pick_ab_part and rd_pick_4partition visit children in coding order.
    for (child, bs) in self.children(bo, size, shape) {
      let decision = if shape != PARTITION_SPLIT {
        Decision::Leaf(self.leaf(child, bs, shape, None, None))
      } else if !self.bottom_up
        && self.candidates(child, bs).contains(&PARTITION_NONE)
      {
        // A single-level top-down trial predicts each SPLIT child as NONE.
        self.trial(child, bs, PARTITION_NONE)
      } else {
        self.search(child, bs, None).0
      };
      children.push(decision);
    }
    self.cw.bc.update_partition_layout(bo, size, shape);
    Decision::Node(shape, children)
  }

  fn emit(
    &mut self, bo: TileBlockOffset, size: BlockSize, tree: &mut Decision,
    mut stats: Option<&mut EncoderStats>, refine: bool,
  ) {
    let Decision::Node(shape, nodes) = tree else { unreachable!() };
    self.write_shape(bo, size, *shape);
    #[cfg(test)]
    if size.width() >= 8 {
      if let Some(s) = stats.as_deref_mut() {
        s.partition_counts[*shape as usize] += 1;
      }
    }
    for ((child, bs), node) in
      self.children(bo, size, *shape).into_iter().zip(nodes)
    {
      match node {
        Decision::Leaf(mode) => {
          self.leaf(child, bs, *shape, Some(mode), stats.as_deref_mut());
        }
        Decision::Node(..) if refine => {
          *node = self.search(child, bs, stats.as_deref_mut()).0;
        }
        Decision::Node(..) => {
          self.emit(child, bs, node, stats.as_deref_mut(), false)
        }
      }
    }
    self.cw.bc.update_partition_layout(bo, size, *shape);
  }

  fn distortion(
    &self, bo: TileBlockOffset, size: BlockSize, tree: &Decision,
  ) -> ScaledDistortion {
    // SAH: test_depth sums the costs of the coded children of this shape.
    if let Decision::Node(shape, nodes) = tree {
      let mut total = ScaledDistortion::zero();
      for ((child, bs), node) in
        self.children(bo, size, *shape).into_iter().zip(nodes)
      {
        total += self.distortion(child, bs, node);
      }
      total
    } else {
      let cfg = &self.ts.input.planes[1].cfg;
      let chroma = has_chroma(
        bo,
        size,
        cfg.xdec,
        cfg.ydec,
        self.fi.sequence.chroma_sampling,
      );
      compute_distortion(self.fi, self.ts, size, chroma, bo, false)
    }
  }

  fn search(
    &mut self, bo: TileBlockOffset, size: BlockSize,
    stats: Option<&mut EncoderStats>,
  ) -> (Decision, f64) {
    // libaom: av1_rd_pick_partition restores the same starting context for each trial.
    let cc = self.cw.checkpoint(&bo, self.fi.sequence.chroma_sampling);
    let pre = self.pre.checkpoint();
    let post = self.post.checkpoint();
    let state = PredictionCheckpoint::new(self.ts, self.cw, bo, size);
    let start_pre = self.pre.tell_frac();
    let start_post = self.post.tell_frac();
    let mut best = None;
    let mut best_cost = f64::INFINITY;
    #[cfg(debug_assertions)]
    let mut best_rate = 0;
    for shape in self.candidates(bo, size) {
      let tree = self.trial(bo, size, shape);
      // SAH: svt_aom_partition_rate_cost charges the parent symbol once, in its edge context.
      let rate = (self.pre.tell_frac() - start_pre)
        + (self.post.tell_frac() - start_post);
      let dist = self.distortion(bo, size, &tree);
      let rd = compute_rd_cost(self.fi, rate, dist);
      if rd < best_cost {
        best_cost = rd;
        best = Some(tree);
        #[cfg(debug_assertions)]
        {
          best_rate = rate;
        }
      }
      self.cw.rollback(&cc);
      self.pre.rollback(&pre);
      self.post.rollback(&post);
      state.restore(self.ts, self.cw, bo, size);
    }
    let mut tree = best.expect("a visible partition must have a legal shape");
    self.emit(bo, size, &mut tree, stats, !self.bottom_up);
    #[cfg(debug_assertions)]
    if self.bottom_up {
      let rate = (self.pre.tell_frac() - start_pre)
        + (self.post.tell_frac() - start_post);
      let dist = self.distortion(bo, size, &tree);
      debug_assert_eq!(best_rate, rate);
      assert_eq!(
        best_cost,
        compute_rd_cost(self.fi, rate, dist),
        "partition replay {bo:?} {size:?}"
      );
    }
    (tree, best_cost)
  }
}

pub(super) fn encode<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, pre: &mut W, post: &mut W, size: BlockSize,
  bo: TileBlockOffset, inter: &InterConfig, stats: &mut EncoderStats,
  bottom_up: bool,
) -> PartitionGroupParameters {
  let mut search = PartitionSearch { fi, ts, cw, pre, post, inter, bottom_up };
  let (tree, rd_cost) = search.search(bo, size, Some(stats));
  let Decision::Node(part_type, _) = tree else { unreachable!() };
  PartitionGroupParameters { part_type, rd_cost, part_modes: ArrayVec::new() }
}
