// SPDX-License-Identifier: BSD-2-Clause

use super::*;

enum Decision {
  Leaf(PartitionParameters),
  ProbedNone(NoneProbe),
  Node(PartitionType, Vec<Decision>),
}

impl Decision {
  fn none_mode(&self) -> Option<&PartitionParameters> {
    match self {
      Self::Node(PARTITION_NONE, nodes) => match nodes.as_slice() {
        [Self::Leaf(mode)] => Some(mode),
        _ => unreachable!(),
      },
      Self::ProbedNone(probe) => Some(&probe.mode),
      _ => None,
    }
  }
}

struct NoneProbe {
  mode: PartitionParameters,
  distortion: ScaledDistortion,
  rate: u32,
  square_cost: f64,
}

// libaom: ab_partitions_search, set_mode_search_ctx. Entries live for one parent.
#[derive(Default)]
struct ShapeHistory {
  square_cost: Option<f64>,
  rect_cost: [Option<f64>; 2],
  rect_has_coeff: [[bool; 2]; 2],
  first_half: [Option<PartitionParameters>; 2],
  split_quads: [Option<PartitionParameters>; 2],
  first_quad_coded_none: bool,
  horz_a_first: Option<PartitionParameters>,
}

impl ShapeHistory {
  fn reusable(
    &self, shape: PartitionType, index: usize,
  ) -> Option<&PartitionParameters> {
    // libaom: ab_partitions_search. The second HORZ_A quadrant is ready only
    // if both preceding searches have the same coded neighbors.
    match (shape, index) {
      (PARTITION_HORZ_A, 0) => self.split_quads[0].as_ref(),
      // SAH: update_redundant also reuses the tested HORZ_A top-left for VERT_A.
      (PARTITION_VERT_A, 0) => {
        self.horz_a_first.as_ref().or(self.split_quads[0].as_ref())
      }
      (PARTITION_HORZ_A, 1) if self.first_quad_coded_none => {
        self.split_quads[1].as_ref()
      }
      (PARTITION_HORZ_B, 0) => self.first_half[0].as_ref(),
      (PARTITION_VERT_B, 0) => self.first_half[1].as_ref(),
      _ => None,
    }
  }

  fn skip(&self, shape: PartitionType) -> bool {
    let direction = match shape {
      PARTITION_HORZ_A | PARTITION_HORZ_B | PARTITION_HORZ_4 => 0,
      PARTITION_VERT_A | PARTITION_VERT_B | PARTITION_VERT_4 => 1,
      _ => return false,
    };
    let (Some(square), Some(rect)) =
      (self.square_cost, self.rect_cost[direction])
    else {
      return false;
    };
    // SAH: set_nsq_search_ctrls (level 1), update_skip_nsq_shapes.
    let weight = match shape {
      PARTITION_HORZ_4 | PARTITION_VERT_4 => 105 + 5,
      PARTITION_HORZ_A | PARTITION_VERT_A
        if !self.rect_has_coeff[direction][0] =>
      {
        105 - 10
      }
      PARTITION_HORZ_B | PARTITION_VERT_B
        if !self.rect_has_coeff[direction][1] =>
      {
        105 - 10
      }
      _ => 105,
    };
    rect > square * f64::from(weight) / 100.
      || self.rect_cost[1 - direction]
        .is_some_and(|other| rect > other * 115. / 100.)
  }
}

// The entropy checkpoints cover CDFs and above/left contexts. Candidate
// encodes also mutate these spatial prediction inputs inside the parent.
struct PredictionCheckpoint<T: Pixel> {
  pixels: [Vec<T>; 3],
  blocks: Vec<Block>,
  coded: Vec<CodedBlockInfo>,
  motion: Vec<MEStats>,
  code_deltas: bool,
  qc: QuantizationContext,
}

impl<T: Pixel> Default for PredictionCheckpoint<T> {
  fn default() -> Self {
    Self {
      pixels: Default::default(),
      blocks: Vec::new(),
      coded: Vec::new(),
      motion: Vec::new(),
      code_deltas: false,
      qc: QuantizationContext::default(),
    }
  }
}

impl<T: Pixel> PredictionCheckpoint<T> {
  fn save(
    &mut self, ts: &TileStateMut<T>, cw: &ContextWriter, bo: TileBlockOffset,
    size: BlockSize, save_motion: bool,
  ) {
    self.code_deltas = cw.bc.code_deltas;
    self.qc = ts.qc;
    self.blocks.clear();
    self.coded.clear();
    self.motion.clear();
    let xs = bo.0.x..(bo.0.x + size.width_mi()).min(ts.mi_width);
    for y in bo.0.y..(bo.0.y + size.height_mi()).min(ts.mi_height) {
      self.blocks.extend_from_slice(&cw.bc.blocks[y][xs.clone()]);
      self.coded.extend_from_slice(&ts.coded_block_info[y][xs.clone()]);
      if save_motion {
        for src in &ts.me_stats {
          self.motion.extend_from_slice(&src[y][xs.clone()]);
        }
      }
    }
    for (pixels, plane) in self.pixels.iter_mut().zip(&ts.rec.planes) {
      pixels.clear();
      if plane.is_null() {
        continue;
      }
      let area = Self::area(bo, size, plane.plane_cfg);
      for src in plane.subregion(area).rows_iter() {
        pixels.extend_from_slice(src);
      }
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
    let mut motion = self.motion.chunks_exact(xs.len());
    for (row, y) in
      (bo.0.y..(bo.0.y + size.height_mi()).min(ts.mi_height)).enumerate()
    {
      let range = row * xs.len()..(row + 1) * xs.len();
      cw.bc.blocks[y][xs.clone()].copy_from_slice(&self.blocks[range.clone()]);
      ts.coded_block_info[y][xs.clone()]
        .copy_from_slice(&self.coded[range.clone()]);
      for (dst, src) in ts.me_stats.iter_mut().zip(&mut motion) {
        dst[y][xs.clone()].copy_from_slice(src);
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
  checkpoints: Vec<PredictionCheckpoint<T>>,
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
    // SAH: svt_aom_set_nsq_geom_ctrls, set_nsq_search_ctrls. Level 1 admits all
    // legal shapes, including HORZ and VERT above the ordinary speed threshold.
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

  fn decide_mode(
    &mut self, bo: TileBlockOffset, size: BlockSize,
  ) -> PartitionParameters {
    // SAH: md_encode_block decides each child with its own reconstructed neighbors.
    let deltas = self.cw.bc.code_deltas;
    self.ts.intra_tx_results.clear();
    self.cw.bc.partition_already_coded = true;
    let mode =
      rdo_mode_decision(self.fi, self.ts, self.cw, size, bo, self.inter);
    self.cw.bc.partition_already_coded = false;
    self.cw.bc.code_deltas = deltas;
    mode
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
      self.decide_mode(bo, size)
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
    best: f64, history: &mut ShapeHistory,
  ) -> Option<(Decision, ScaledDistortion)> {
    let start = (self.pre.tell_frac(), self.post.tell_frac());
    self.write_shape(bo, size, shape);
    let symbol_rate = self.rate_since(start);
    let mut children = Vec::new();
    let mut distortion = ScaledDistortion::zero();
    let mut spent = compute_rd_cost(self.fi, symbol_rate, distortion);
    // libaom: rd_pick_rect_partition, rd_pick_ab_part and rd_pick_4partition visit children in coding order.
    for (index, (child, bs)) in
      self.children(bo, size, shape).into_iter().enumerate()
    {
      // SAH: test_depth. The rest of the children cannot improve a losing prefix.
      if spent >= best {
        return None;
      }
      let (decision, child_dist) = if shape != PARTITION_SPLIT {
        let mode =
          self.leaf(child, bs, shape, history.reusable(shape, index), None);
        let decision = Decision::Leaf(mode);
        let dist = self.distortion(child, bs, &decision);
        (decision, dist)
      } else if !self.bottom_up
        && self.candidates(child, bs).contains(&PARTITION_NONE)
      {
        // A single-level top-down trial predicts each SPLIT child as NONE.
        let start = (self.pre.tell_frac(), self.post.tell_frac());
        let mut probe_history = ShapeHistory::default();
        let (tree, dist) = self.trial(
          child,
          bs,
          PARTITION_NONE,
          best - spent,
          &mut probe_history,
        )?;
        let Decision::Node(_, mut nodes) = tree else { unreachable!() };
        let Some(Decision::Leaf(mode)) = nodes.pop() else { unreachable!() };
        let probe = NoneProbe {
          mode,
          distortion: dist,
          rate: self.rate_since(start),
          square_cost: probe_history.square_cost.unwrap(),
        };
        (Decision::ProbedNone(probe), dist)
      } else {
        // libaom: av1_rd_pick_partition carries the remaining RD budget down.
        // An edge top-down search refines its children after choosing its shape.
        // Its provisional score is not a lower bound for that refined tree.
        let remaining =
          if self.bottom_up { best - spent } else { f64::INFINITY };
        // libaom: set_mode_cache_for_partition_ab retains the tested child
        // NONE even when it loses. Its mode RDO uses a fresh writer and
        // omits partition symbols. Only a matching coded prefix is reusable.
        let capture = if self.bottom_up
          && size.width() >= 16
          && (index == 0 || index == 1 && history.first_quad_coded_none)
        {
          Some(&mut history.split_quads[index])
        } else {
          None
        };
        let (tree, _, dist) =
          self.search(child, bs, None, remaining, None, capture)?;
        (tree, dist)
      };
      distortion += child_dist;
      let rate = self.rate_since(start);
      spent = compute_rd_cost(self.fi, rate, distortion);
      match (&decision, shape) {
        (Decision::Leaf(_), PARTITION_NONE) => {
          history.square_cost =
            Some(compute_rd_cost(self.fi, rate - symbol_rate, distortion));
        }
        (Decision::Leaf(mode), PARTITION_HORZ_A)
          if index == 0 && !mode.pred_mode_chroma.is_cfl() =>
        {
          history.horz_a_first = Some(mode.clone());
        }
        (Decision::Leaf(mode), PARTITION_HORZ | PARTITION_VERT) => {
          let d = usize::from(shape == PARTITION_VERT);
          history.rect_has_coeff[d][index] =
            mode.has_coeff && mode.skip == crate::rdo::BlockSkip::None;
          // libaom: rectangular_partition_search marks the first half ready
          // before processing the second. The encoder has no palette modes.
          // SAH: update_redundant uses any tested first half, even if the next was pruned.
          if index == 0 && !mode.pred_mode_chroma.is_cfl() {
            history.first_half[d] = Some(mode.clone());
          }
          if index == 1 {
            history.rect_cost[d] =
              Some(compute_rd_cost(self.fi, rate - symbol_rate, distortion));
          }
        }
        (_, PARTITION_SPLIT) if index < 2 => {
          if let Some(mode) =
            decision.none_mode().filter(|mode| !mode.pred_mode_chroma.is_cfl())
          {
            if index == 0 {
              history.first_quad_coded_none = true;
            }
            if history.split_quads[index].is_none() {
              history.split_quads[index] = Some(mode.clone());
            }
          }
        }
        _ => {}
      }
      children.push(decision);
    }
    self.cw.bc.update_partition_layout(bo, size, shape);
    Some((Decision::Node(shape, children), distortion))
  }

  fn rate_since(&mut self, start: (u32, u32)) -> u32 {
    (self.pre.tell_frac() - start.0) + (self.post.tell_frac() - start.1)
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
    let mut unchanged_prefix = true;
    for ((child, bs), node) in
      self.children(bo, size, *shape).into_iter().zip(nodes)
    {
      match node {
        Decision::Leaf(mode) => {
          self.leaf(child, bs, *shape, Some(mode), stats.as_deref_mut());
        }
        Decision::ProbedNone(probe) => {
          debug_assert!(refine);
          // libaom: av1_rd_pick_partition reuses ready NONE results. A changed
          // preceding child invalidates the later probes' prediction contexts.
          *node = self
            .search(
              child,
              bs,
              stats.as_deref_mut(),
              f64::INFINITY,
              unchanged_prefix.then_some(&*probe),
              None,
            )
            .expect("an unbounded partition must have a legal shape")
            .0;
          unchanged_prefix &=
            matches!(node, Decision::Node(PARTITION_NONE, _));
        }
        Decision::Node(..) if refine && !unchanged_prefix => {
          *node = self
            .search(child, bs, stats.as_deref_mut(), f64::INFINITY, None, None)
            .expect("an unbounded partition must have a legal shape")
            .0;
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
      let mode = match tree {
        Decision::Leaf(mode)
        | Decision::ProbedNone(NoneProbe { mode, .. }) => mode,
        Decision::Node(..) => unreachable!(),
      };
      let cfg = &self.ts.input.planes[1].cfg;
      let chroma = has_chroma(
        bo,
        size,
        cfg.xdec,
        cfg.ydec,
        self.fi.sequence.chroma_sampling,
      );
      compute_distortion(
        self.fi,
        self.ts,
        size,
        chroma,
        bo,
        false,
        mode.tx_size,
      )
    }
  }

  fn search(
    &mut self, bo: TileBlockOffset, size: BlockSize,
    stats: Option<&mut EncoderStats>, budget: f64, probe: Option<&NoneProbe>,
    mut capture_none: Option<&mut Option<PartitionParameters>>,
  ) -> Option<(Decision, f64, ScaledDistortion)> {
    // libaom: av1_rd_pick_partition restores the same starting context for each trial.
    let cc = self.cw.checkpoint(&bo, self.fi.sequence.chroma_sampling);
    let pre = self.pre.checkpoint();
    let post = self.post.checkpoint();
    let start_pre = self.pre.tell_frac();
    let start_post = self.post.tell_frac();
    let shapes = self.candidates(bo, size);
    let mut state = self.checkpoints.pop().unwrap_or_default();
    if shapes.as_slice() == [PARTITION_NONE] {
      // libaom: av1_rd_pick_partition encodes the selected NONE mode. With no
      // competing shape the emitted block supplies both rate and distortion.
      let mode = if let Some(probe) = probe {
        probe.mode.clone()
      } else {
        self.write_shape(bo, size, PARTITION_NONE);
        let rate = self.rate_since((start_pre, start_post));
        if compute_rd_cost(self.fi, rate, ScaledDistortion::zero()) >= budget {
          self.cw.rollback(&cc);
          self.pre.rollback(&pre);
          self.post.rollback(&post);
          self.checkpoints.push(state);
          return None;
        }
        // Mode selection only reads the motion grid; leaf writes it on commit.
        state.save(self.ts, self.cw, bo, size, false);
        self.cw.bc.blocks.for_each(bo, size, |b| b.partition = PARTITION_NONE);
        let mode = self.decide_mode(bo, size);
        self.cw.rollback(&cc);
        self.pre.rollback(&pre);
        self.post.rollback(&post);
        state.restore(self.ts, self.cw, bo, size);
        mode
      };
      self.checkpoints.push(state);
      if let Some(slot) = capture_none {
        if !mode.pred_mode_chroma.is_cfl() {
          *slot = Some(mode.clone());
        }
      }
      let mut tree =
        Decision::Node(PARTITION_NONE, vec![Decision::Leaf(mode)]);
      self.emit(bo, size, &mut tree, stats, false);
      let dist = self.distortion(bo, size, &tree);
      let rate = self.rate_since((start_pre, start_post));
      let cost = compute_rd_cost(self.fi, rate, dist);
      return (cost < budget).then_some((tree, cost, dist));
    }
    state.save(self.ts, self.cw, bo, size, true);
    let mut best = None;
    let mut best_cost = budget;
    let mut history = ShapeHistory::default();
    #[cfg(debug_assertions)]
    let mut best_rate = 0;
    for shape in shapes {
      if shape == PARTITION_NONE {
        if let Some(probe) = probe {
          history.square_cost = Some(probe.square_cost);
          best_cost = compute_rd_cost(self.fi, probe.rate, probe.distortion);
          debug_assert!(best_cost < budget);
          best = Some((
            Decision::Node(shape, vec![Decision::Leaf(probe.mode.clone())]),
            probe.distortion,
          ));
          #[cfg(debug_assertions)]
          {
            best_rate = probe.rate;
          }
          continue;
        }
      }
      if history.skip(shape) {
        continue;
      }
      if let Some((tree, dist)) =
        self.trial(bo, size, shape, best_cost, &mut history)
      {
        // SAH: svt_aom_partition_rate_cost charges the parent symbol once.
        if shape == PARTITION_NONE {
          if let Some(slot) = capture_none.as_deref_mut() {
            *slot = tree
              .none_mode()
              .filter(|mode| !mode.pred_mode_chroma.is_cfl())
              .cloned();
          }
        }
        let rate = self.rate_since((start_pre, start_post));
        let rd = compute_rd_cost(self.fi, rate, dist);
        if rd < best_cost {
          best_cost = rd;
          best = Some((tree, dist));
          #[cfg(debug_assertions)]
          {
            best_rate = rate;
          }
        }
      }
      self.cw.rollback(&cc);
      self.pre.rollback(&pre);
      self.post.rollback(&post);
      state.restore(self.ts, self.cw, bo, size);
    }
    self.checkpoints.push(state);
    let (mut tree, mut dist) = best?;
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
    if !self.bottom_up && matches!(&tree, Decision::Node(PARTITION_SPLIT, _)) {
      dist = self.distortion(bo, size, &tree);
    }
    Some((tree, best_cost, dist))
  }
}

pub(super) fn encode<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, pre: &mut W, post: &mut W, size: BlockSize,
  bo: TileBlockOffset, inter: &InterConfig, stats: &mut EncoderStats,
  bottom_up: bool,
) -> PartitionGroupParameters {
  let mut search = PartitionSearch {
    fi,
    ts,
    cw,
    pre,
    post,
    inter,
    bottom_up,
    checkpoints: Vec::new(),
  };
  let (tree, rd_cost, _) = search
    .search(bo, size, Some(stats), f64::INFINITY, None, None)
    .expect("a visible partition must have a legal shape");
  let Decision::Node(part_type, _) = tree else { unreachable!() };
  PartitionGroupParameters { part_type, rd_cost, part_modes: ArrayVec::new() }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn partition_horz_a_reuses_second_quadrant_only_after_coded_none() {
    let mut history = ShapeHistory {
      split_quads: [
        Some(PartitionParameters::default()),
        Some(PartitionParameters {
          pred_mode_luma: PredictionMode::H_PRED,
          ..Default::default()
        }),
      ],
      ..Default::default()
    };
    assert!(history.reusable(PARTITION_HORZ_A, 0).is_some());
    assert!(history.reusable(PARTITION_HORZ_A, 1).is_none());

    history.first_quad_coded_none = true;
    let reused = history.reusable(PARTITION_HORZ_A, 1).unwrap();
    assert!(reused.pred_mode_luma == PredictionMode::H_PRED);
  }

  #[test]
  fn partition_slowest_nsq_shape_gates() {
    let mut history = ShapeHistory {
      square_cost: Some(100.),
      rect_cost: [Some(105.), None],
      rect_has_coeff: [[true, false], [true, true]],
      ..Default::default()
    };
    assert!(!history.skip(PARTITION_HORZ_A));
    assert!(history.skip(PARTITION_HORZ_B));
    assert!(!history.skip(PARTITION_HORZ_4));
    assert!(!history.skip(PARTITION_VERT_B));
    history.rect_cost[0] = Some(110.);
    assert!(history.skip(PARTITION_HORZ_A));
    assert!(!history.skip(PARTITION_HORZ_4));
    history.rect_cost[0] = Some(111.);
    assert!(history.skip(PARTITION_HORZ_4));
    history.square_cost = Some(200.);
    history.rect_cost = [Some(100.), Some(115.)];
    assert!(!history.skip(PARTITION_VERT_A));
    history.rect_cost[1] = Some(116.);
    assert!(history.skip(PARTITION_VERT_A));
    assert!(!history.skip(PARTITION_VERT));
    history.square_cost = None;
    assert!(!history.skip(PARTITION_VERT_A));
  }
}
