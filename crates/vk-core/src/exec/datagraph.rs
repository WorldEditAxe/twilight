//! `vkCmdDispatchDataGraphARM` (see [`crate::datagraph`]): the graph of the session's pipeline runs on the host, over the elements of the
//! tensors bound to the data graph bind point as the commands before it left them, and the outputs are written back as buffer updates
//! (the bytes between elements that the strides leave keep what they hold).

use super::*;
use crate::datagraph::Session;
use crate::tosa::{self, HostTensor};

/// The index of the sets bound to `bind_point` in the bound sets: graphics (and the rest) 0, compute 1, data graph 2.
pub(super) fn bind_index(bind_point: VkPipelineBindPoint) -> usize {
    match bind_point {
        VK_PIPELINE_BIND_POINT_COMPUTE => 1,
        VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM => 2,
        _ => 0,
    }
}

impl Exec<'_> {
    pub(super) fn dispatch_data_graph(&mut self, session: &Arc<Session>) {
        let Some(graph) = session.graph().cloned() else { return };
        let bp = bind_index(VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM);
        self.resolve_descriptor_buffers(bp);
        // The array element of the descriptor a resource is bound as.
        let element = |set: u32, binding: u32| graph.resources.iter().find(|r| r.set == set && r.binding == binding).map_or(0, |r| r.element);

        let mut inputs = Vec::with_capacity(graph.module.inputs.len());
        for i in &graph.module.inputs {
            let Some(view) = self.bound_tensor(bp, i.set, i.binding, element(i.set, i.binding)) else {
                diag(&format!("the data graph dispatch has no tensor bound for the input {} (set {}, binding {})", i.name, i.set, i.binding));
                return;
            };
            let tensor = view.tensor.clone();
            let dims: Vec<usize> = tensor.shape.dims.iter().map(|&d| d as usize).collect();
            if dims != i.ty.shape || tensor.shape.element != tosa::element_size(i.ty.elem) as u64 {
                diag(&format!("the tensor bound for the input {} is {:?} of {} byte elements, the graph reads {:?} of {:?}", i.name, dims, tensor.shape.element, i.ty.shape, i.ty.elem));
                return;
            }
            self.sync_tensor_link(&tensor, false);
            let strides: Vec<usize> = tensor.shape.strides.iter().map(|&s| s as usize).collect();
            let bytes = self.buffer_contents(tensor.buffer(), 0, tensor.shape.size);
            inputs.push(HostTensor::load(i.ty.elem, &dims, &strides, &bytes));
        }

        let outputs = match tosa::run(&graph.module, &inputs, &graph.constants) {
            Ok(o) => o,
            Err(e) => {
                diag(&format!("the data graph {} failed: {e}", graph.module.name));
                return;
            }
        };

        for (o, result) in graph.module.outputs.iter().zip(&outputs) {
            let Some(view) = self.bound_tensor(bp, o.set, o.binding, element(o.set, o.binding)) else {
                diag(&format!("the data graph dispatch has no tensor bound for the output {} (set {}, binding {})", o.name, o.set, o.binding));
                continue;
            };
            let tensor = view.tensor.clone();
            let dims: Vec<usize> = tensor.shape.dims.iter().map(|&d| d as usize).collect();
            if dims != result.shape || tensor.shape.element != tosa::element_size(result.elem) as u64 {
                diag(&format!("the tensor bound for the output {} is {:?} of {} byte elements, the graph writes {:?} of {:?}", o.name, dims, tensor.shape.element, result.shape, result.elem));
                continue;
            }
            self.sync_tensor_link(&tensor, true);
            let strides: Vec<usize> = tensor.shape.strides.iter().map(|&s| s as usize).collect();
            let mut bytes = self.buffer_contents(tensor.buffer(), 0, tensor.shape.size);
            result.store(&strides, &mut bytes);
            self.write_bytes(tensor.buffer(), 0, &bytes);
        }
        self.flush_image_mirrors();
    }
}
